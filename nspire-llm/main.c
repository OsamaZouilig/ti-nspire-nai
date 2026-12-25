/*
 * nAI v2.2 — Quantized (Q4_0 / Q8_0) Transformer Inference Engine for TI-Nspire
 *
 * Architecture & Hardware Target:
 *   - Runs natively offline on TI-Nspire CX / CX II CAS (32-bit ARM926EJ-S,
 *     no hardware FPU, ~22–24 MB max contiguous malloc(), 32,768 Hz crystal timer).
 *   - Supports 4-bit Q4_0 ("NSQ4" v1: 18 B per 32-weight block = fp16 scale +
 *     16 packed nibbles) for ~35.93M-param v2.0–v2.2 models, plus full
 *     backwards compatibility with 8-bit Q8_0 ("NSQ8" v1) v1.2 models.
 *
 * v2.2 Speed & Runtime Capabilities:
 *   1. 32-byte ARM926EJ-S cache-line alignment across all weight tensors,
 *      activations, quantized scratch vectors, KV caches, and RoPE tables, plus
 *      precomputed inv_sqrt_head and inv_dim constants at startup.
 *   2. Zero-spill unrolled ARMv5TE SMLABB/SMLABT kernels using pre-widened
 *      int16_t activations (2x fewer loads and 2x fewer branches) and 2-token
 *      weight-reuse kernels (matmul_q4_batch2 / forward_batch2).
 *   3. Exact-greedy STEM N-gram / suffix speculative decoding (~16 KB static
 *      draft table) + 2-token batched prompt prefill.
 *   4. Native TI-OS CAS hook + upgraded C symbolic integrator (LIATE by parts,
 *      arctan/sqrt, definite F(b)-F(a)), interactive 320x240 <plot> viewer,
 *      Ctrl+S session export, and 64-token sliding 2-turn KV context retention.
 */

#if !defined(NSPIRE_HOST_TEST)
#include <os.h>
#else
#include <libndls.h>
#include <time.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include "cas_bridge.h"
#include "ui.h"

#define EN_MODEL_Q4_PATH      "/documents/nspire-llm/en/model_q4.bin.tns"
#define EN_MODEL_Q8_PATH      "/documents/nspire-llm/en/model_q8.bin.tns"
#define EN_TOKENIZER_PATH     "/documents/nspire-llm/en/tokenizer.bin.tns"
#define FR_MODEL_Q4_PATH      "/documents/nspire-llm/fr/model_q4.bin.tns"
#define FR_MODEL_Q8_PATH      "/documents/nspire-llm/fr/model_q8.bin.tns"
#define FR_TOKENIZER_PATH     "/documents/nspire-llm/fr/tokenizer.bin.tns"
#define LEGACY_MODEL_Q4_PATH  "/documents/nspire-llm/model_q4.bin.tns"
#define LEGACY_MODEL_Q8_PATH  "/documents/nspire-llm/model_q8.bin.tns"
#define LEGACY_TOKENIZER_PATH "/documents/nspire-llm/tokenizer.bin.tns"
#define EXPORT_DOC_NAME       "nAI_notes.tns"
#define EXPORT_TXT_NAME       "nAI_notes.txt.tns"
#define ANCHOR_MAX_TOKENS     64

static char g_app_dir[192] = "/documents/nspire-llm";

static void init_app_dir(const char *argv0) {
    if (!argv0 || argv0[0] == '\0') {
        snprintf(g_app_dir, sizeof(g_app_dir), "/documents/nspire-llm");
        return;
    }
    char tmp[192];
    snprintf(tmp, sizeof(tmp), "%s", argv0);
    char *s1 = strrchr(tmp, '/');
    char *s2 = strrchr(tmp, '\\');
    char *sep = (s1 && s2) ? ((s1 > s2) ? s1 : s2) : (s1 ? s1 : s2);
    if (!sep) {
        snprintf(g_app_dir, sizeof(g_app_dir), "/documents/nspire-llm");
        return;
    }
    if (sep == tmp) {
        g_app_dir[0] = '/';
        g_app_dir[1] = '\0';
        return;
    }
    *sep = '\0';
    snprintf(g_app_dir, sizeof(g_app_dir), "%s", tmp);
}

#define Q8_MAGIC        0x3851534E /* "NSQ8" */
#define Q8_VERSION      1
#define Q8_GROUP_SIZE   32

#define Q4_MAGIC        0x3451534E /* "NSQ4" */
#define Q4_VERSION      1
#define Q4_GROUP_SIZE   32

#define MAX_SEQ_LEN     256
#define MAX_GEN_TOKENS  256
#define DEMO_PROMPT_EN \
    "Q: A 12V source feeds a 470 ohm and 1000 ohm resistor in series. Find the current.\nA:"
#define DEMO_PROMPT_FR \
    "Q: Une source de 12V alimente deux resistances de 470 ohm et 1000 ohm en serie. Calcule le courant.\nA:"
#define DEMO_PROMPT_LEGACY "Once upon a time"
#define DEMO_PROMPT_V12 "<|user|>R = 100 ohms, I = 1 amp, V = ?<|assistant|>"

#define CALC_MAX_EXPR   96
#define CALC_OPEN_TAG   "<calc>"
#define CALC_CLOSE_TAG  "</calc>"
#define CAS_OPEN_TAG    "<cas>"
#define CAS_CLOSE_TAG   "</cas>"
#define PLOT_OPEN_TAG   "<plot>"
#define PLOT_CLOSE_TAG  "</plot>"
#define BOS_ID          1
#define EOS_ID          2
#define USER_TAG_ID     4
#define ASSISTANT_TAG_ID 5
#define SYSTEM_TAG_ID   6
#define EOS_TOKEN_TEXT  "<|endoftext|>"

#if defined(NSPIRE_CX2) && (NSPIRE_CX2 == 1)
#define BUILD_TARGET_TAG "CX2"
#elif defined(__ARM_ARCH_5TE__) || defined(__ARM_FEATURE_DSP)
#define BUILD_TARGET_TAG "CX"
#else
#define BUILD_TARGET_TAG "HOST"
#endif

#if (defined(__ARM_ARCH_5TE__) || defined(__ARM_FEATURE_DSP)) && !defined(__thumb__)
#define BUILD_KERNEL_TAG "SMLABB"
#else
#define BUILD_KERNEL_TAG "C"
#endif

/* SP804 Dual-Timer 1 (32,768 Hz crystal clock on CX & CX II) */
#define TIMER1_HZ       32768ULL
#if !defined(NSPIRE_HOST_TEST)
#define TIMER1_LOAD     (*(volatile uint32_t *)0x900D0000)
#define TIMER1_VALUE    (*(volatile uint32_t *)0x900D0004)
#define TIMER1_CTRL     (*(volatile uint32_t *)0x900D0008)
#endif

typedef struct {
#if !defined(NSPIRE_HOST_TEST)
    uint32_t saved_load;
    uint32_t saved_ctrl;
    uint32_t t_start;
#else
    clock_t t_start;
#endif
} NspireTimer;

static void nspire_timer_start(NspireTimer *t) {
#if !defined(NSPIRE_HOST_TEST)
    t->saved_load = TIMER1_LOAD;
    t->saved_ctrl = TIMER1_CTRL;
    TIMER1_CTRL = 0;
    TIMER1_LOAD = 0xFFFFFFFFu;
    TIMER1_CTRL = 0x82u;
    t->t_start = TIMER1_VALUE;
#else
    t->t_start = clock();
#endif
}

static uint32_t nspire_timer_elapsed_ms(const NspireTimer *t) {
#if !defined(NSPIRE_HOST_TEST)
    uint32_t elapsed_ticks = t->t_start - TIMER1_VALUE;
    return (uint32_t)(((uint64_t)elapsed_ticks * 1000ULL) / TIMER1_HZ);
#else
    clock_t dt = clock() - t->t_start;
    return (uint32_t)(((uint64_t)dt * 1000ULL) / (uint64_t)CLOCKS_PER_SEC);
#endif
}

static uint64_t nspire_timer_tok_s_x100(const NspireTimer *t, int gen_count) {
    if (gen_count <= 0) {
        return 0ULL;
    }
#if !defined(NSPIRE_HOST_TEST)
    uint32_t elapsed_ticks = t->t_start - TIMER1_VALUE;
    if (elapsed_ticks == 0) {
        elapsed_ticks = 1;
    }
    return ((uint64_t)gen_count * TIMER1_HZ * 100ULL) / (uint64_t)elapsed_ticks;
#else
    uint32_t ms = nspire_timer_elapsed_ms(t);
    if (ms == 0) {
        ms = 1;
    }
    return ((uint64_t)gen_count * 100000ULL) / (uint64_t)ms;
#endif
}

static void nspire_timer_stop(NspireTimer *t) {
#if !defined(NSPIRE_HOST_TEST)
    TIMER1_CTRL = 0;
    TIMER1_LOAD = t->saved_load;
    TIMER1_CTRL = t->saved_ctrl;
#else
    (void)t;
#endif
}

/* =========================================================================
 * Model & Quantized Tensor Structures
 * ========================================================================= */

typedef struct {
    int32_t magic;
    int32_t version;
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t vocab_size;
    int32_t seq_len;
    int32_t shared_weights;
    int32_t group_size;
} Q8Header;

typedef struct {
    uint16_t d;      /* IEEE-754 binary16 block scale (amax / 7.0) */
    uint8_t  qs[16]; /* 32 packed nibbles: low=even, high=odd, signed=nibble-8 */
} Q4Block;

typedef char nsq4_block_size_check[(sizeof(Q4Block) == 18) ? 1 : -1] __attribute__((unused));

typedef struct {
    int8_t  *q;        /* [n_elems] symmetric INT8 weights (Q8_0) */
    int32_t *s;        /* [n_elems / 32] Q16.16 block max-abs scale (Q8_0) */
    Q4Block *q4;       /* [n_elems / 32] packed 4-bit blocks (Q4_0) */
    int      is_q4;    /* 1 if Q4_0, 0 if Q8_0 */
    size_t   n_elems;
} Q8Tensor;

typedef struct {
    int8_t  *q;        /* [n_elems] dynamic INT8 activations (Q8_0) */
    int16_t *q16;      /* [n_elems] 32B-aligned INT16 activations (SMLABB/SMLABT Q4_0) */
    int32_t *s;        /* [n_elems / 32] Q16.16 block max-abs scale */
    int32_t *sum8;     /* [n_elems / 32] 8 * sum(q[0..31]) for Q4_0 offset removal */
} Q8Vec;

typedef struct {
    float   *rms_att;  /* [dim] */
    float   *rms_ffn;  /* [dim] */
    Q8Tensor wq;       /* [dim, dim] */
    Q8Tensor wk;       /* [kv_dim, dim] */
    Q8Tensor wv;       /* [kv_dim, dim] */
    Q8Tensor wo;       /* [dim, dim] */
    Q8Tensor w1;       /* [hidden_dim, dim] */
    Q8Tensor w2;       /* [dim, hidden_dim] */
    Q8Tensor w3;       /* [hidden_dim, dim] */
} LayerWeights;

typedef enum {
    LOAD_MODE_NONE = 0,
    LOAD_MODE_CONTIGUOUS = 1,
    LOAD_MODE_PER_TENSOR = 2,
    LOAD_MODE_STREAMING = 3
} LoadMode;

typedef struct {
    Q8Header      cfg;
    int           is_q4;         /* 1 for NSQ4 (Q4_0), 0 for NSQ8 (Q8_0) */
    LoadMode      load_mode;
    uint8_t      *blob_raw;      /* original malloc pointer for aligned contiguous blob */
    uint8_t      *blob;          /* contiguous whole-model buffer (weights 32B-aligned) */
    FILE         *stream_fp;     /* open model file handle in LOAD_MODE_STREAMING */
    long         *layer_offsets; /* [n_layers] byte offsets in stream_fp */
    int           loaded_layer;  /* currently cached layer index in streaming mode */
    Q8Tensor      token_emb;     /* [vocab_size, dim] */
    LayerWeights *layers;        /* [n_layers] in RAM modes, [1] in streaming mode */
    float        *rms_final;     /* [dim] */
    Q8Tensor     *wcls;          /* points to &token_emb if shared, else heap */
    Q8Tensor      wcls_own;
} Model;

typedef struct {
    float  *x;           /* [dim] activation at current time step */
    float  *xb;          /* [dim] buffer inside residual branch */
    float  *xb2;         /* [dim] second buffer inside residual branch */
    float  *hb;          /* [hidden_dim] FFN gate buffer */
    float  *hb2;         /* [hidden_dim] FFN up-projection buffer */
    Q8Vec   xq;          /* [max(dim, hidden_dim)] quantized vector scratch */
    float  *q;           /* [dim] query */
    float  *k;           /* [kv_dim] key */
    float  *v;           /* [kv_dim] value */
    float  *att;         /* [n_heads * seq_len] attention scores */
    float  *logits;      /* [vocab_size] output logits */

    /* Second token slot for 2-token batched prefill & speculative verification */
    float  *x2;          /* [dim] */
    float  *xb_b2;       /* [dim] */
    float  *xb2_b2;      /* [dim] */
    float  *hb_b2;       /* [hidden_dim] */
    float  *hb2_b2;      /* [hidden_dim] */
    Q8Vec   xq2;         /* [max(dim, hidden_dim)] */
    float  *q2;          /* [dim] */
    float  *k2;          /* [kv_dim] */
    float  *v2;          /* [kv_dim] */
    float  *att2;        /* [n_heads * seq_len] */
    float  *logits2;     /* [vocab_size] */

    int8_t *key_cache;   /* [n_layers * seq_len * kv_dim] INT8 K cache */
    float  *key_scales;  /* [n_layers * seq_len] per-token K dequant scale */
    int8_t *value_cache; /* [n_layers * seq_len * kv_dim] INT8 V cache */
    float  *value_scales;/* [n_layers * seq_len] per-token V dequant scale */
    float  *rope_cos;    /* [seq_len * (head_size / 2)] precomputed cos */
    float  *rope_sin;    /* [seq_len * (head_size / 2)] precomputed sin */
    float   inv_sqrt_head; /* precomputed 1 / sqrt(head_size) */
    float   inv_dim;       /* precomputed 1 / dim */
    int     kv_pos;      /* current KV cache position (reset per turn) */
} RunState;

typedef struct {
    char   *str;
    int32_t id;
} TokenIndex;

typedef struct {
    int32_t     vocab_size;
    int32_t     max_token_length;
    char       *arena;        /* single contiguous buffer for all vocab strings */
    char      **vocab;        /* [vocab_size] pointers into arena */
    float      *vocab_scores; /* [vocab_size] BPE merge scores */
    TokenIndex *sorted_vocab; /* [vocab_size] sorted for bsearch lookup */
    char       *merge_buf;    /* reusable BPE merge scratch (zero-leak prompt loop) */
    size_t      merge_buf_cap;
    unsigned char byte_pieces[512]; /* single-byte fallback strings */
    int         byte_to_id[256]; /* O(1) raw-byte lookup for Byte-Level BPE */
    int         is_chat_v12;     /* 1 if V=4096 Byte-Level BPE with <|user|>/<|assistant|> */
} Tokenizer;

/* =========================================================================
 * 32-Byte Cache-Line Aligned Allocators & File Loading Helpers
 * ========================================================================= */

static void *aligned32_alloc(size_t bytes) {
    if (bytes == 0) {
        bytes = 1;
    }
    void *raw = malloc(bytes + 32u + sizeof(void *));
    if (!raw) {
        return NULL;
    }
    uintptr_t addr = ((uintptr_t)raw + sizeof(void *) + 31u) & ~(uintptr_t)31u;
    ((void **)addr)[-1] = raw;
    return (void *)addr;
}

static void *aligned32_calloc(size_t count, size_t elem_size) {
    size_t bytes = count * elem_size;
    void *p = aligned32_alloc(bytes);
    if (p && bytes > 0) {
        memset(p, 0, bytes);
    }
    return p;
}

static void aligned32_free(void *ptr) {
    if (ptr) {
        free(((void **)ptr)[-1]);
    }
}

static int read_exact(FILE *f, void *dst, size_t bytes) {
    return fread(dst, 1, bytes, f) == bytes;
}

static int alloc_q_tensor(Q8Tensor *t, size_t n_elems, int is_q4) {
    size_t n_blocks = n_elems / Q8_GROUP_SIZE;
    t->n_elems = n_elems;
    t->is_q4 = is_q4 ? 1 : 0;
    t->q = NULL;
    t->s = NULL;
    t->q4 = NULL;
    if (t->is_q4) {
        t->q4 = (Q4Block *)aligned32_alloc(n_blocks * sizeof(Q4Block));
        if (!t->q4) {
            t->n_elems = 0;
            return 0;
        }
        return 1;
    }
    t->q = (int8_t *)aligned32_alloc(n_elems);
    t->s = (int32_t *)aligned32_alloc(n_blocks * sizeof(int32_t));
    if (!t->q || !t->s) {
        aligned32_free(t->q);
        aligned32_free(t->s);
        t->q = NULL;
        t->s = NULL;
        t->n_elems = 0;
        return 0;
    }
    return 1;
}

static int read_q_into(FILE *f, Q8Tensor *t) {
    size_t n_blocks = t->n_elems / Q8_GROUP_SIZE;
    if (t->is_q4) {
        return read_exact(f, t->q4, n_blocks * sizeof(Q4Block));
    }
    return read_exact(f, t->q, t->n_elems) &&
           read_exact(f, t->s, n_blocks * sizeof(int32_t));
}

static int read_q_tensor(FILE *f, Q8Tensor *t, size_t n_elems, int is_q4) {
    if (!alloc_q_tensor(t, n_elems, is_q4)) {
        return 0;
    }
    return read_q_into(f, t);
}

static void free_q_tensor(Q8Tensor *t) {
    aligned32_free(t->q);
    aligned32_free(t->s);
    aligned32_free(t->q4);
    t->q = NULL;
    t->s = NULL;
    t->q4 = NULL;
    t->is_q4 = 0;
    t->n_elems = 0;
}

static void free_layer_weights(LayerWeights *lw) {
    free(lw->rms_att);
    free(lw->rms_ffn);
    lw->rms_att = NULL;
    lw->rms_ffn = NULL;
    free_q_tensor(&lw->wq);
    free_q_tensor(&lw->wk);
    free_q_tensor(&lw->wv);
    free_q_tensor(&lw->wo);
    free_q_tensor(&lw->w1);
    free_q_tensor(&lw->w2);
    free_q_tensor(&lw->w3);
}

static int alloc_layer_weights(LayerWeights *lw, int dim, int hidden_dim, int kv_dim, int is_q4) {
    memset(lw, 0, sizeof(*lw));
    lw->rms_att = (float *)malloc((size_t)dim * sizeof(float));
    lw->rms_ffn = (float *)malloc((size_t)dim * sizeof(float));
    if (!lw->rms_att || !lw->rms_ffn ||
        !alloc_q_tensor(&lw->wq, (size_t)dim * (size_t)dim, is_q4) ||
        !alloc_q_tensor(&lw->wk, (size_t)kv_dim * (size_t)dim, is_q4) ||
        !alloc_q_tensor(&lw->wv, (size_t)kv_dim * (size_t)dim, is_q4) ||
        !alloc_q_tensor(&lw->wo, (size_t)dim * (size_t)dim, is_q4) ||
        !alloc_q_tensor(&lw->w1, (size_t)hidden_dim * (size_t)dim, is_q4) ||
        !alloc_q_tensor(&lw->w2, (size_t)dim * (size_t)hidden_dim, is_q4) ||
        !alloc_q_tensor(&lw->w3, (size_t)hidden_dim * (size_t)dim, is_q4)) {
        free_layer_weights(lw);
        return 0;
    }
    return 1;
}

static int read_layer_weights_into(FILE *f, LayerWeights *lw,
                                   int dim, int hidden_dim, int kv_dim) {
    (void)hidden_dim;
    (void)kv_dim;
    return read_exact(f, lw->rms_att, (size_t)dim * sizeof(float)) &&
           read_exact(f, lw->rms_ffn, (size_t)dim * sizeof(float)) &&
           read_q_into(f, &lw->wq) &&
           read_q_into(f, &lw->wk) &&
           read_q_into(f, &lw->wv) &&
           read_q_into(f, &lw->wo) &&
           read_q_into(f, &lw->w1) &&
           read_q_into(f, &lw->w2) &&
           read_q_into(f, &lw->w3);
}

static size_t q_tensor_bytes(size_t n_elems, int is_q4) {
    size_t n_blocks = n_elems / Q8_GROUP_SIZE;
    if (is_q4) {
        return n_blocks * sizeof(Q4Block);
    }
    return n_elems + n_blocks * sizeof(int32_t);
}

static size_t layer_disk_bytes(int dim, int hidden_dim, int kv_dim, int is_q4) {
    return 2u * (size_t)dim * sizeof(float) +
           q_tensor_bytes((size_t)dim * (size_t)dim, is_q4) +
           q_tensor_bytes((size_t)kv_dim * (size_t)dim, is_q4) +
           q_tensor_bytes((size_t)kv_dim * (size_t)dim, is_q4) +
           q_tensor_bytes((size_t)dim * (size_t)dim, is_q4) +
           q_tensor_bytes((size_t)hidden_dim * (size_t)dim, is_q4) +
           q_tensor_bytes((size_t)dim * (size_t)hidden_dim, is_q4) +
           q_tensor_bytes((size_t)hidden_dim * (size_t)dim, is_q4);
}

static size_t expected_model_bytes(const Q8Header *cfg) {
    int is_q4 = (cfg->magic == Q4_MAGIC);
    int dim = cfg->dim;
    int hidden_dim = cfg->hidden_dim;
    int kv_dim = (dim * cfg->n_kv_heads) / cfg->n_heads;
    size_t total = sizeof(Q8Header);
    total += q_tensor_bytes((size_t)cfg->vocab_size * (size_t)dim, is_q4);
    total += (size_t)cfg->n_layers * layer_disk_bytes(dim, hidden_dim, kv_dim, is_q4);
    total += (size_t)dim * sizeof(float);
    if (!cfg->shared_weights) {
        total += q_tensor_bytes((size_t)cfg->vocab_size * (size_t)dim, is_q4);
    }
    return total;
}

static void bind_q_from_blob(uint8_t **ptr, Q8Tensor *t, size_t n_elems, int is_q4) {
    size_t n_blocks = n_elems / Q8_GROUP_SIZE;
    t->n_elems = n_elems;
    t->is_q4 = is_q4 ? 1 : 0;
    if (t->is_q4) {
        t->q = NULL;
        t->s = NULL;
        t->q4 = (Q4Block *)(*ptr);
        *ptr += n_blocks * sizeof(Q4Block);
        return;
    }
    t->q4 = NULL;
    t->q = (int8_t *)(*ptr);
    *ptr += n_elems;
    t->s = (int32_t *)(*ptr);
    *ptr += n_blocks * sizeof(int32_t);
}

static float *bind_f32_from_blob(uint8_t **ptr, size_t n_elems, int *aligned_ok) {
    if (((uintptr_t)(*ptr) & 3u) != 0u) {
        *aligned_ok = 0;
    }
    float *p = (float *)(*ptr);
    *ptr += n_elems * sizeof(float);
    return p;
}

static void free_model(Model *m) {
    if (m->load_mode == LOAD_MODE_CONTIGUOUS) {
        free(m->layers);
        free(m->blob_raw);
    } else {
        free_q_tensor(&m->token_emb);
        if (m->layers) {
            int n_alloc = (m->load_mode == LOAD_MODE_STREAMING) ? 1 : m->cfg.n_layers;
            for (int l = 0; l < n_alloc; l++) {
                free_layer_weights(&m->layers[l]);
            }
            free(m->layers);
        }
        free(m->rms_final);
        if (!m->cfg.shared_weights) {
            free_q_tensor(&m->wcls_own);
        }
        free(m->layer_offsets);
        if (m->stream_fp) {
            fclose(m->stream_fp);
        }
    }
    memset(m, 0, sizeof(*m));
}

static int load_stream_layer(Model *m, int l) {
    if (m->loaded_layer == l) {
        return 1;
    }
    int dim = m->cfg.dim;
    int hidden_dim = m->cfg.hidden_dim;
    int kv_dim = (dim * m->cfg.n_kv_heads) / m->cfg.n_heads;
    if (fseek(m->stream_fp, m->layer_offsets[l], SEEK_SET) != 0 ||
        !read_layer_weights_into(m->stream_fp, &m->layers[0], dim, hidden_dim, kv_dim)) {
        return 0;
    }
    m->loaded_layer = l;
    return 1;
}

static const char *load_mode_name(LoadMode mode) {
    if (mode == LOAD_MODE_CONTIGUOUS) return "RAM preload";
    if (mode == LOAD_MODE_PER_TENSOR) return "RAM per-tensor";
    if (mode == LOAD_MODE_STREAMING)  return "Flash stream";
    return "Unknown";
}

/*
 * Load a quantized NSQ4 ("NSQ4") or NSQ8 ("NSQ8") binary model checkpoint.
 *
 * Binary layout:
 *   - 44-byte Q8Header (11 int32 fields: magic, version, dim, hidden_dim,
 *     n_layers, n_heads, n_kv_heads, vocab_size, seq_len, shared_weights, group_size)
 *   - token_emb[vocab_size, dim] (quantized)
 *   - n_layers x (rms_att[dim] f32, rms_ffn[dim] f32, wq, wk, wv, wo, w1, w2, w3)
 *   - rms_final[dim] f32, plus optional untied wcls[vocab_size, dim]
 *
 * Fallback chain: contiguous RAM preload -> per-tensor RAM -> flash stream.
 */
static int load_model(const char *path, Model *m) {
    memset(m, 0, sizeof(*m));
    FILE *f = fopen(path, "rb");
    if (!f) {
        return 0;
    }

    Q8Header hdr;
    if (!read_exact(f, &hdr, sizeof(Q8Header))) {
        fclose(f);
        return 0;
    }
    int is_q8 = (hdr.magic == Q8_MAGIC && hdr.version == Q8_VERSION);
    int is_q4 = (hdr.magic == Q4_MAGIC && hdr.version == Q4_VERSION);
    if ((!is_q8 && !is_q4) ||
        hdr.group_size != Q8_GROUP_SIZE || hdr.dim <= 0 ||
        hdr.hidden_dim <= 0 || hdr.n_layers <= 0 || hdr.n_heads <= 0 ||
        hdr.n_kv_heads <= 0 || hdr.vocab_size <= 0 || hdr.seq_len <= 0 ||
        (hdr.dim % hdr.n_heads) != 0 || (hdr.n_heads % hdr.n_kv_heads) != 0) {
        fclose(f);
        return 0;
    }

    int dim = hdr.dim;
    int hidden_dim = hdr.hidden_dim;
    int n_layers = hdr.n_layers;
    int kv_dim = (dim * hdr.n_kv_heads) / hdr.n_heads;
    if ((dim % Q8_GROUP_SIZE) != 0 || (hidden_dim % Q8_GROUP_SIZE) != 0 ||
        (kv_dim % Q8_GROUP_SIZE) != 0) {
        fclose(f);
        return 0;
    }

    size_t total_bytes = expected_model_bytes(&hdr);
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 0;
    }
    long file_size = ftell(f);
    if (file_size < 0 || (size_t)file_size < total_bytes) {
        fclose(f);
        return 0;
    }

    /*
     * 1. Fast path: single contiguous RAM preload (with padding so weights start
     *    right at a 32-byte ARM926EJ-S cache-line boundary after Q8Header).
     */
    size_t hdr_pad = (32u - (sizeof(Q8Header) % 32u)) % 32u;
    uint8_t *blob_raw = (uint8_t *)malloc(total_bytes + 32u + hdr_pad);
    if (blob_raw != NULL) {
        uintptr_t base32 = ((uintptr_t)blob_raw + 31u) & ~(uintptr_t)31u;
        uint8_t *blob = (uint8_t *)(base32 + hdr_pad);
        LayerWeights *layers = (LayerWeights *)calloc((size_t)n_layers, sizeof(LayerWeights));
        if (layers != NULL && (((uintptr_t)blob & 3u) == 0u) &&
            fseek(f, 0, SEEK_SET) == 0 && read_exact(f, blob, total_bytes)) {
            int aligned_ok = 1;
            m->cfg = hdr;
            m->is_q4 = is_q4;
            m->load_mode = LOAD_MODE_CONTIGUOUS;
            m->blob_raw = blob_raw;
            m->blob = blob;
            m->layers = layers;
            m->loaded_layer = -1;

            uint8_t *ptr = blob + sizeof(Q8Header);
            bind_q_from_blob(&ptr, &m->token_emb, (size_t)hdr.vocab_size * (size_t)dim, is_q4);
            for (int l = 0; l < n_layers; l++) {
                LayerWeights *lw = &m->layers[l];
                lw->rms_att = bind_f32_from_blob(&ptr, (size_t)dim, &aligned_ok);
                lw->rms_ffn = bind_f32_from_blob(&ptr, (size_t)dim, &aligned_ok);
                bind_q_from_blob(&ptr, &lw->wq, (size_t)dim * (size_t)dim, is_q4);
                bind_q_from_blob(&ptr, &lw->wk, (size_t)kv_dim * (size_t)dim, is_q4);
                bind_q_from_blob(&ptr, &lw->wv, (size_t)kv_dim * (size_t)dim, is_q4);
                bind_q_from_blob(&ptr, &lw->wo, (size_t)dim * (size_t)dim, is_q4);
                bind_q_from_blob(&ptr, &lw->w1, (size_t)hidden_dim * (size_t)dim, is_q4);
                bind_q_from_blob(&ptr, &lw->w2, (size_t)dim * (size_t)hidden_dim, is_q4);
                bind_q_from_blob(&ptr, &lw->w3, (size_t)hidden_dim * (size_t)dim, is_q4);
            }
            m->rms_final = bind_f32_from_blob(&ptr, (size_t)dim, &aligned_ok);
            if (hdr.shared_weights) {
                m->wcls = &m->token_emb;
            } else {
                bind_q_from_blob(&ptr, &m->wcls_own, (size_t)hdr.vocab_size * (size_t)dim, is_q4);
                m->wcls = &m->wcls_own;
            }
            if (aligned_ok) {
                fclose(f);
                if (m->cfg.seq_len > MAX_SEQ_LEN) {
                    m->cfg.seq_len = MAX_SEQ_LEN;
                }
                return 1;
            }
            memset(m, 0, sizeof(*m));
        }
        free(layers);
    }
    free(blob_raw);

    /*
     * 2. Fallback: per-tensor RAM allocation (handles fragmented heaps or unaligned offsets).
     */
    if (fseek(f, (long)sizeof(Q8Header), SEEK_SET) == 0) {
        m->cfg = hdr;
        m->is_q4 = is_q4;
        m->load_mode = LOAD_MODE_PER_TENSOR;
        m->loaded_layer = -1;
        int ok = read_q_tensor(f, &m->token_emb, (size_t)hdr.vocab_size * (size_t)dim, is_q4);
        if (ok) {
            m->layers = (LayerWeights *)calloc((size_t)n_layers, sizeof(LayerWeights));
            ok = (m->layers != NULL);
        }
        for (int l = 0; ok && l < n_layers; l++) {
            LayerWeights *lw = &m->layers[l];
            ok = alloc_layer_weights(lw, dim, hidden_dim, kv_dim, is_q4) &&
                 read_layer_weights_into(f, lw, dim, hidden_dim, kv_dim);
        }
        if (ok) {
            m->rms_final = (float *)malloc((size_t)dim * sizeof(float));
            ok = (m->rms_final != NULL) &&
                 read_exact(f, m->rms_final, (size_t)dim * sizeof(float));
        }
        if (ok) {
            if (hdr.shared_weights) {
                m->wcls = &m->token_emb;
            } else {
                ok = read_q_tensor(f, &m->wcls_own, (size_t)hdr.vocab_size * (size_t)dim, is_q4);
                m->wcls = &m->wcls_own;
            }
        }
        if (ok) {
            fclose(f);
            if (m->cfg.seq_len > MAX_SEQ_LEN) {
                m->cfg.seq_len = MAX_SEQ_LEN;
            }
            return 1;
        }
        free_model(m);
    }

    /*
     * 3. Emergency fallback: single-layer flash streaming (keeps only one layer
     *    buffer in RAM and seeks/reads each layer from flash on demand).
     */
    if (fseek(f, (long)sizeof(Q8Header), SEEK_SET) != 0) {
        fclose(f);
        return 0;
    }

    m->cfg = hdr;
    m->is_q4 = is_q4;
    m->load_mode = LOAD_MODE_STREAMING;
    m->stream_fp = f;
    m->loaded_layer = -1;

    if (!read_q_tensor(f, &m->token_emb, (size_t)hdr.vocab_size * (size_t)dim, is_q4)) {
        free_model(m);
        return 0;
    }

    m->layers = (LayerWeights *)calloc(1, sizeof(LayerWeights));
    m->layer_offsets = (long *)malloc((size_t)n_layers * sizeof(long));
    if (!m->layers || !m->layer_offsets ||
        !alloc_layer_weights(&m->layers[0], dim, hidden_dim, kv_dim, is_q4)) {
        free_model(m);
        return 0;
    }

    size_t lbytes = layer_disk_bytes(dim, hidden_dim, kv_dim, is_q4);
    for (int l = 0; l < n_layers; l++) {
        long off = ftell(f);
        if (off < 0 || fseek(f, (long)lbytes, SEEK_CUR) != 0) {
            free_model(m);
            return 0;
        }
        m->layer_offsets[l] = off;
    }

    m->rms_final = (float *)malloc((size_t)dim * sizeof(float));
    if (!m->rms_final || !read_exact(f, m->rms_final, (size_t)dim * sizeof(float))) {
        free_model(m);
        return 0;
    }

    if (hdr.shared_weights) {
        m->wcls = &m->token_emb;
    } else {
        if (!read_q_tensor(f, &m->wcls_own, (size_t)hdr.vocab_size * (size_t)dim, is_q4)) {
            free_model(m);
            return 0;
        }
        m->wcls = &m->wcls_own;
    }

    if (m->cfg.seq_len > MAX_SEQ_LEN) {
        m->cfg.seq_len = MAX_SEQ_LEN;
    }
    return 1;
}

static void free_run_state(RunState *s) {
    aligned32_free(s->x);
    aligned32_free(s->xb);
    aligned32_free(s->xb2);
    aligned32_free(s->hb);
    aligned32_free(s->hb2);
    aligned32_free(s->xq.q);
    aligned32_free(s->xq.q16);
    aligned32_free(s->xq.s);
    aligned32_free(s->xq.sum8);
    aligned32_free(s->q);
    aligned32_free(s->k);
    aligned32_free(s->v);
    aligned32_free(s->att);
    aligned32_free(s->logits);

    aligned32_free(s->x2);
    aligned32_free(s->xb_b2);
    aligned32_free(s->xb2_b2);
    aligned32_free(s->hb_b2);
    aligned32_free(s->hb2_b2);
    aligned32_free(s->xq2.q);
    aligned32_free(s->xq2.q16);
    aligned32_free(s->xq2.s);
    aligned32_free(s->xq2.sum8);
    aligned32_free(s->q2);
    aligned32_free(s->k2);
    aligned32_free(s->v2);
    aligned32_free(s->att2);
    aligned32_free(s->logits2);

    aligned32_free(s->key_cache);
    aligned32_free(s->key_scales);
    aligned32_free(s->value_cache);
    aligned32_free(s->value_scales);
    aligned32_free(s->rope_cos);
    aligned32_free(s->rope_sin);
    memset(s, 0, sizeof(*s));
}

static int alloc_run_state(RunState *s, const Q8Header *p) {
    memset(s, 0, sizeof(*s));
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int kv_dim = (dim * p->n_kv_heads) / p->n_heads;
    int head_size = dim / p->n_heads;
    int max_vec = (hidden_dim > dim) ? hidden_dim : dim;
    size_t kv_cache_elems = (size_t)p->n_layers * (size_t)p->seq_len * (size_t)kv_dim;
    size_t kv_scale_elems = (size_t)p->n_layers * (size_t)p->seq_len;
    size_t rope_elems = (size_t)p->seq_len * (size_t)(head_size / 2);

    s->x           = (float *)aligned32_calloc((size_t)dim, sizeof(float));
    s->xb          = (float *)aligned32_calloc((size_t)dim, sizeof(float));
    s->xb2         = (float *)aligned32_calloc((size_t)dim, sizeof(float));
    s->hb          = (float *)aligned32_calloc((size_t)hidden_dim, sizeof(float));
    s->hb2         = (float *)aligned32_calloc((size_t)hidden_dim, sizeof(float));
    s->xq.q        = (int8_t *)aligned32_calloc((size_t)max_vec, sizeof(int8_t));
    s->xq.q16      = (int16_t *)aligned32_calloc((size_t)max_vec, sizeof(int16_t));
    s->xq.s        = (int32_t *)aligned32_calloc((size_t)(max_vec / Q8_GROUP_SIZE), sizeof(int32_t));
    s->xq.sum8     = (int32_t *)aligned32_calloc((size_t)(max_vec / Q8_GROUP_SIZE), sizeof(int32_t));
    s->q           = (float *)aligned32_calloc((size_t)dim, sizeof(float));
    s->k           = (float *)aligned32_calloc((size_t)kv_dim, sizeof(float));
    s->v           = (float *)aligned32_calloc((size_t)kv_dim, sizeof(float));
    s->att         = (float *)aligned32_calloc((size_t)p->n_heads * (size_t)p->seq_len, sizeof(float));
    s->logits      = (float *)aligned32_calloc((size_t)p->vocab_size, sizeof(float));

    s->x2          = (float *)aligned32_calloc((size_t)dim, sizeof(float));
    s->xb_b2       = (float *)aligned32_calloc((size_t)dim, sizeof(float));
    s->xb2_b2      = (float *)aligned32_calloc((size_t)dim, sizeof(float));
    s->hb_b2       = (float *)aligned32_calloc((size_t)hidden_dim, sizeof(float));
    s->hb2_b2      = (float *)aligned32_calloc((size_t)hidden_dim, sizeof(float));
    s->xq2.q       = (int8_t *)aligned32_calloc((size_t)max_vec, sizeof(int8_t));
    s->xq2.q16     = (int16_t *)aligned32_calloc((size_t)max_vec, sizeof(int16_t));
    s->xq2.s       = (int32_t *)aligned32_calloc((size_t)(max_vec / Q8_GROUP_SIZE), sizeof(int32_t));
    s->xq2.sum8    = (int32_t *)aligned32_calloc((size_t)(max_vec / Q8_GROUP_SIZE), sizeof(int32_t));
    s->q2          = (float *)aligned32_calloc((size_t)dim, sizeof(float));
    s->k2          = (float *)aligned32_calloc((size_t)kv_dim, sizeof(float));
    s->v2          = (float *)aligned32_calloc((size_t)kv_dim, sizeof(float));
    s->att2        = (float *)aligned32_calloc((size_t)p->n_heads * (size_t)p->seq_len, sizeof(float));
    s->logits2     = (float *)aligned32_calloc((size_t)p->vocab_size, sizeof(float));

    s->key_cache   = (int8_t *)aligned32_calloc(kv_cache_elems, sizeof(int8_t));
    s->key_scales  = (float *)aligned32_calloc(kv_scale_elems, sizeof(float));
    s->value_cache = (int8_t *)aligned32_calloc(kv_cache_elems, sizeof(int8_t));
    s->value_scales= (float *)aligned32_calloc(kv_scale_elems, sizeof(float));
    s->rope_cos    = (float *)aligned32_alloc(rope_elems * sizeof(float));
    s->rope_sin    = (float *)aligned32_alloc(rope_elems * sizeof(float));

    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 ||
        !s->xq.q || !s->xq.q16 || !s->xq.s || !s->xq.sum8 ||
        !s->q || !s->k || !s->v || !s->att || !s->logits ||
        !s->x2 || !s->xb_b2 || !s->xb2_b2 || !s->hb_b2 || !s->hb2_b2 ||
        !s->xq2.q || !s->xq2.q16 || !s->xq2.s || !s->xq2.sum8 ||
        !s->q2 || !s->k2 || !s->v2 || !s->att2 || !s->logits2 ||
        !s->key_cache || !s->key_scales || !s->value_cache || !s->value_scales ||
        !s->rope_cos || !s->rope_sin) {
        free_run_state(s);
        return 0;
    }

    s->inv_sqrt_head = 1.0f / sqrtf((float)head_size);
    s->inv_dim       = 1.0f / (float)dim;

    /* Precompute RoPE cos/sin lookup tables once at startup. */
    int half = head_size / 2;
    for (int pos = 0; pos < p->seq_len; pos++) {
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(10000.0f, (float)(2 * i) / (float)head_size);
            float val = (float)pos * freq;
            s->rope_cos[pos * half + i] = cosf(val);
            s->rope_sin[pos * half + i] = sinf(val);
        }
    }
    return 1;
}

/*
 * Clear the KV cache and reset kv_pos = 0 without touching the visual UI state,
 * giving each new prompt the full seq_len (256-token) window while keeping
 * scrollback bubbles and VAR drawers inspectable.
 */
static void reset_kv_cache(RunState *s, const Q8Header *p) {
    if (!s) {
        return;
    }
    s->kv_pos = 0;
    if (!p) {
        return;
    }
    int kv_dim = (p->n_heads > 0) ? ((p->dim * p->n_kv_heads) / p->n_heads) : 0;
    size_t kv_cache_elems = (size_t)p->n_layers * (size_t)p->seq_len * (size_t)kv_dim;
    size_t kv_scale_elems = (size_t)p->n_layers * (size_t)p->seq_len;
    size_t att_elems = (size_t)p->n_heads * (size_t)p->seq_len;
    if (s->key_cache)    memset(s->key_cache, 0, kv_cache_elems * sizeof(int8_t));
    if (s->key_scales)   memset(s->key_scales, 0, kv_scale_elems * sizeof(float));
    if (s->value_cache)  memset(s->value_cache, 0, kv_cache_elems * sizeof(int8_t));
    if (s->value_scales) memset(s->value_scales, 0, kv_scale_elems * sizeof(float));
    if (s->att)          memset(s->att, 0, att_elems * sizeof(float));
    if (s->att2)         memset(s->att2, 0, att_elems * sizeof(float));
}

/* =========================================================================
 * Pure-Integer Q8_0 MatMul & Quantization Kernels
 * ========================================================================= */

/* Decode IEEE-754 binary16 (FP16) into IEEE-754 binary32 (float). */
static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x3FFu);
    uint32_t bits;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 113u; /* 127 - 14 */
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float res;
    memcpy(&res, &bits, sizeof(res));
    return res;
}

/*
 * Convert positive/signed IEEE-754 binary16 directly into fixed-point Q8.24
 * (1.0f == 1 << 24) using pure integer shifts, avoiding soft-float emulation
 * inside matmul_q4's inner block-scale loop on ARM926EJ-S.
 */
static inline int32_t fp16_to_q24(uint16_t h) {
    uint32_t mag = (uint32_t)(h & 0x7FFFu);
    if (mag == 0u) {
        return 0;
    }
    uint32_t exp = mag >> 10;
    uint32_t mant = mag & 0x3FFu;
    int32_t q24;
    if (exp == 0u) {
        q24 = (int32_t)mant;
    } else if (exp <= 21u) {
        q24 = (int32_t)((1024u | mant) << (exp - 1u));
    } else {
        q24 = 0x7FFFFFFF;
    }
    return (h & 0x8000u) ? -q24 : q24;
}

static void dequantize_row_q8(float *out, const Q8Tensor *w, int row, int dim) {
    size_t row_off = (size_t)row * (size_t)dim;
    int n_blocks = dim / Q8_GROUP_SIZE;
    const int8_t *q = w->q + row_off;
    const int32_t *s = w->s + (row_off / Q8_GROUP_SIZE);
    const float inv_127_q16 = 1.0f / (127.0f * 65536.0f);

    for (int b = 0; b < n_blocks; b++) {
        float scale = (float)s[b] * inv_127_q16;
        const int8_t *qb = q + b * Q8_GROUP_SIZE;
        float *ob = out + b * Q8_GROUP_SIZE;
        for (int i = 0; i < Q8_GROUP_SIZE; i++) {
            ob[i] = (float)qb[i] * scale;
        }
    }
}

static void dequant_row_q4(float *out, const Q8Tensor *w, int row, int dim) {
    int n_blocks = dim / Q4_GROUP_SIZE;
    const Q4Block *wb = w->q4 + (size_t)row * (size_t)n_blocks;

    for (int b = 0; b < n_blocks; b++) {
        float scale = fp16_to_f32(wb[b].d);
        const uint8_t *qs = wb[b].qs;
        float *ob = out + b * Q4_GROUP_SIZE;
        for (int j = 0; j < 16; j++) {
            uint8_t packed = qs[j];
            int q0 = (int)(packed & 0x0Fu) - 8;
            int q1 = (int)(packed >> 4) - 8;
            ob[2 * j]     = (float)q0 * scale;
            ob[2 * j + 1] = (float)q1 * scale;
        }
    }
}

static inline void dequantize_row(float *out, const Q8Tensor *w, int row, int dim) {
    if (w->is_q4) {
        dequant_row_q4(out, w, row, dim);
    } else {
        dequantize_row_q8(out, w, row, dim);
    }
}

static void quantize_vec_q8(const float * __restrict x, Q8Vec * __restrict out, int n) {
    int n_blocks = n / Q8_GROUP_SIZE;
    int16_t * __restrict qb16_base = out->q16;
    for (int b = 0; b < n_blocks; b++) {
        const float * __restrict xb = x + b * Q8_GROUP_SIZE;
        int8_t * __restrict qb = out->q + b * Q8_GROUP_SIZE;
        int16_t * __restrict qb16 = qb16_base ? (qb16_base + b * Q8_GROUP_SIZE) : NULL;
        float x_max = 0.0f;
        for (int i = 0; i < Q8_GROUP_SIZE; i++) {
            float av = fabsf(xb[i]);
            if (av > x_max) {
                x_max = av;
            }
        }
        if (x_max == 0.0f) {
            out->s[b] = 0;
            if (out->sum8) out->sum8[b] = 0;
            memset(qb, 0, Q8_GROUP_SIZE);
            if (qb16) memset(qb16, 0, Q8_GROUP_SIZE * sizeof(int16_t));
            continue;
        }
        int32_t s_q16 = (int32_t)(x_max * 65536.0f + 0.5f);
        if (s_q16 == 0) {
            s_q16 = 1;
        }
        out->s[b] = s_q16;

        float inv = 127.0f / x_max;
        int32_t sum_q = 0;
        for (int i = 0; i < Q8_GROUP_SIZE; i++) {
            float scaled = xb[i] * inv;
            int32_t qv = (scaled >= 0.0f) ? (int32_t)(scaled + 0.5f) : (int32_t)(scaled - 0.5f);
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            qb[i] = (int8_t)qv;
            if (qb16) qb16[i] = (int16_t)qv;
            sum_q += qv;
        }
        if (out->sum8) {
            out->sum8[b] = sum_q * 8;
        }
    }
}

/*
 * Zero-spill ARMv5TE DSP signed 16x16->32 multiply-accumulate (SMLABB)
 * 32-element block kernels: 8 iterations x 4 elements = 32 MACs per row,
 * using 10 registers in 2-row mode and 7 registers in 1-row mode so GCC
 * never spills inside the inner loop.
 */
static inline void dot32_2row_q8(const int8_t **wb0_p, const int8_t **wb1_p,
                                 const int8_t **xb_p,
                                 int32_t *out0, int32_t *out1) {
#if (defined(__ARM_ARCH_5TE__) || defined(__ARM_FEATURE_DSP)) && !defined(__thumb__)
    const int8_t *wb0 = *wb0_p;
    const int8_t *wb1 = *wb1_p;
    const int8_t *xb  = *xb_p;
    int32_t acc0 = 0, acc1 = 0;
    int32_t cnt = 8; /* 8 iterations * 4 elements = 32 elements */
    int32_t x0, x1, w0, w1;
    __asm__ volatile (
        "1:\n\t"
        "ldrsb %[x0], [%[xb]], #1\n\t"
        "ldrsb %[w0], [%[wb0]], #1\n\t"
        "ldrsb %[w1], [%[wb1]], #1\n\t"
        "ldrsb %[x1], [%[xb]], #1\n\t"
        "smlabb %[acc0], %[w0], %[x0], %[acc0]\n\t"
        "ldrsb %[w0], [%[wb0]], #1\n\t"
        "smlabb %[acc1], %[w1], %[x0], %[acc1]\n\t"
        "ldrsb %[w1], [%[wb1]], #1\n\t"
        "smlabb %[acc0], %[w0], %[x1], %[acc0]\n\t"
        "ldrsb %[x0], [%[xb]], #1\n\t"
        "smlabb %[acc1], %[w1], %[x1], %[acc1]\n\t"
        "ldrsb %[w0], [%[wb0]], #1\n\t"
        "ldrsb %[w1], [%[wb1]], #1\n\t"
        "ldrsb %[x1], [%[xb]], #1\n\t"
        "smlabb %[acc0], %[w0], %[x0], %[acc0]\n\t"
        "ldrsb %[w0], [%[wb0]], #1\n\t"
        "smlabb %[acc1], %[w1], %[x0], %[acc1]\n\t"
        "ldrsb %[w1], [%[wb1]], #1\n\t"
        "subs %[cnt], %[cnt], #1\n\t"
        "smlabb %[acc0], %[w0], %[x1], %[acc0]\n\t"
        "smlabb %[acc1], %[w1], %[x1], %[acc1]\n\t"
        "bne 1b\n\t"
        : [wb0] "+r" (wb0), [wb1] "+r" (wb1), [xb] "+r" (xb),
          [acc0] "+r" (acc0), [acc1] "+r" (acc1), [cnt] "+r" (cnt),
          [x0] "=&r" (x0), [x1] "=&r" (x1), [w0] "=&r" (w0), [w1] "=&r" (w1)
        :
        : "cc", "memory"
    );
    *wb0_p = wb0;
    *wb1_p = wb1;
    *xb_p  = xb;
    *out0  = acc0;
    *out1  = acc1;
#else
    const int8_t *wb0 = *wb0_p;
    const int8_t *wb1 = *wb1_p;
    const int8_t *xb  = *xb_p;
    int32_t acc0 = 0, acc1 = 0;
    for (int i = 0; i < Q8_GROUP_SIZE; i++) {
        int32_t xv = (int32_t)xb[i];
        acc0 += (int32_t)wb0[i] * xv;
        acc1 += (int32_t)wb1[i] * xv;
    }
    *wb0_p = wb0 + Q8_GROUP_SIZE;
    *wb1_p = wb1 + Q8_GROUP_SIZE;
    *xb_p  = xb + Q8_GROUP_SIZE;
    *out0  = acc0;
    *out1  = acc1;
#endif
}

static inline int32_t dot32_1row_q8(const int8_t **wb_p, const int8_t **xb_p) {
#if (defined(__ARM_ARCH_5TE__) || defined(__ARM_FEATURE_DSP)) && !defined(__thumb__)
    const int8_t *wb = *wb_p;
    const int8_t *xb = *xb_p;
    int32_t acc = 0;
    int32_t cnt = 8; /* 8 iterations * 4 elements = 32 elements */
    int32_t x0, x1, w0;
    __asm__ volatile (
        "1:\n\t"
        "ldrsb %[x0], [%[xb]], #1\n\t"
        "ldrsb %[w0], [%[wb]], #1\n\t"
        "ldrsb %[x1], [%[xb]], #1\n\t"
        "smlabb %[acc], %[w0], %[x0], %[acc]\n\t"
        "ldrsb %[w0], [%[wb]], #1\n\t"
        "ldrsb %[x0], [%[xb]], #1\n\t"
        "smlabb %[acc], %[w0], %[x1], %[acc]\n\t"
        "ldrsb %[w0], [%[wb]], #1\n\t"
        "ldrsb %[x1], [%[xb]], #1\n\t"
        "smlabb %[acc], %[w0], %[x0], %[acc]\n\t"
        "ldrsb %[w0], [%[wb]], #1\n\t"
        "subs %[cnt], %[cnt], #1\n\t"
        "smlabb %[acc], %[w0], %[x1], %[acc]\n\t"
        "bne 1b\n\t"
        : [wb] "+r" (wb), [xb] "+r" (xb),
          [acc] "+r" (acc), [cnt] "+r" (cnt),
          [x0] "=&r" (x0), [x1] "=&r" (x1), [w0] "=&r" (w0)
        :
        : "cc", "memory"
    );
    *wb_p = wb;
    *xb_p = xb;
    return acc;
#else
    const int8_t *wb = *wb_p;
    const int8_t *xb = *xb_p;
    int32_t acc = 0;
    for (int i = 0; i < Q8_GROUP_SIZE; i++) {
        acc += (int32_t)wb[i] * (int32_t)xb[i];
    }
    *wb_p = wb + Q8_GROUP_SIZE;
    *xb_p = xb + Q8_GROUP_SIZE;
    return acc;
#endif
}

/*
 * Matrix-vector product: out[d] = W[d, n] * x[n]
 * Optimized for ARM926EJ-S (-mcpu=arm926ej-s -O3):
 *   - 2-row tiling halves activation vector & scale loads per output pair.
 *   - Zero-spill inline ARMv5TE SMLABB loops avoid register pressure.
 *   - Block scales are combined into int32_t Q16.16 once per 32-element block.
 */
__attribute__((noinline))
static void matmul_q8(float * __restrict out,
                      const Q8Vec * __restrict x,
                      const Q8Tensor * __restrict w,
                      int n, int d) {
    const int n_blocks = n / Q8_GROUP_SIZE;
    const int8_t * __restrict xq_base = x->q;
    const int32_t * __restrict xs = x->s;
    const float post_scale = 1.0f / (127.0f * 127.0f * 65536.0f);
    int r = 0;

    for (; r + 1 < d; r += 2) {
        size_t row_off0 = (size_t)r * (size_t)n;
        size_t row_off1 = row_off0 + (size_t)n;
        const int8_t *wb0 = w->q + row_off0;
        const int8_t *wb1 = w->q + row_off1;
        const int8_t *xb  = xq_base;
        const int32_t * __restrict ws0 = w->s + (row_off0 / Q8_GROUP_SIZE);
        const int32_t * __restrict ws1 = w->s + (row_off1 / Q8_GROUP_SIZE);
        int64_t acc0_q16 = 0;
        int64_t acc1_q16 = 0;

        for (int b = 0; b < n_blocks; b++) {
            int32_t idot0 = 0;
            int32_t idot1 = 0;
            dot32_2row_q8(&wb0, &wb1, &xb, &idot0, &idot1);

            int64_t xsb = (int64_t)xs[b];
            int32_t bs0 = (int32_t)(((int64_t)ws0[b] * xsb) >> 16);
            int32_t bs1 = (int32_t)(((int64_t)ws1[b] * xsb) >> 16);
            acc0_q16 += (int64_t)idot0 * (int64_t)bs0;
            acc1_q16 += (int64_t)idot1 * (int64_t)bs1;
        }

        out[r]     = (float)acc0_q16 * post_scale;
        out[r + 1] = (float)acc1_q16 * post_scale;
    }

    for (; r < d; r++) {
        size_t row_off = (size_t)r * (size_t)n;
        const int8_t *wb = w->q + row_off;
        const int8_t *xb = xq_base;
        const int32_t * __restrict ws = w->s + (row_off / Q8_GROUP_SIZE);
        int64_t acc_q16 = 0;

        for (int b = 0; b < n_blocks; b++) {
            int32_t idot = dot32_1row_q8(&wb, &xb);
            int32_t bs = (int32_t)(((int64_t)ws[b] * (int64_t)xs[b]) >> 16);
            acc_q16 += (int64_t)idot * (int64_t)bs;
        }

        out[r] = (float)acc_q16 * post_scale;
    }
}

/*
 * Zero-spill ARMv5TE DSP Q4_0 signed nibble dot-product kernels (v2.2).
 * Computes sum((u_i - 8) * x_i) = sum(u_i * x_i) - 8 * sum(x_i) seeded with
 * acc = -x_sum8. Processes 4 weights per loop iteration using 16-bit halfword
 * nibble loads (ldrh) + 32-bit packed INT16 activation loads (ldr) and
 * SMLABB / SMLABT instructions (11 registers in 2-row mode, 0 stack spills).
 */
static inline void dot32_2row_q4(const uint8_t *qs0, const uint8_t *qs1,
                                 const int16_t *xb, int32_t x_sum8,
                                 int32_t *out0, int32_t *out1) {
#if (defined(__ARM_ARCH_5TE__) || defined(__ARM_FEATURE_DSP)) && !defined(__thumb__)
    int32_t acc0 = -x_sum8;
    int32_t acc1 = -x_sum8;
    int32_t cnt = 8; /* 8 iterations * 4 elements = 32 elements per row */
    int32_t xp0, xp1, b0, b1, tmp;
    __asm__ volatile (
        "1:\n\t"
        "ldrh   %[b0], [%[qs0]], #2\n\t"
        "ldr    %[xp0], [%[xb]], #4\n\t"
        "ldrh   %[b1], [%[qs1]], #2\n\t"
        "ldr    %[xp1], [%[xb]], #4\n\t"
        "and    %[tmp], %[b0], #15\n\t"
        "mov    %[b0], %[b0], lsr #4\n\t"
        "smlabb %[acc0], %[tmp], %[xp0], %[acc0]\n\t"
        "and    %[tmp], %[b1], #15\n\t"
        "mov    %[b1], %[b1], lsr #4\n\t"
        "smlabb %[acc1], %[tmp], %[xp0], %[acc1]\n\t"
        "and    %[tmp], %[b0], #15\n\t"
        "mov    %[b0], %[b0], lsr #4\n\t"
        "smlabt %[acc0], %[tmp], %[xp0], %[acc0]\n\t"
        "and    %[tmp], %[b1], #15\n\t"
        "mov    %[b1], %[b1], lsr #4\n\t"
        "smlabt %[acc1], %[tmp], %[xp0], %[acc1]\n\t"
        "and    %[tmp], %[b0], #15\n\t"
        "mov    %[b0], %[b0], lsr #4\n\t"
        "smlabb %[acc0], %[tmp], %[xp1], %[acc0]\n\t"
        "and    %[tmp], %[b1], #15\n\t"
        "mov    %[b1], %[b1], lsr #4\n\t"
        "smlabb %[acc1], %[tmp], %[xp1], %[acc1]\n\t"
        "smlabt %[acc0], %[b0], %[xp1], %[acc0]\n\t"
        "subs   %[cnt], %[cnt], #1\n\t"
        "smlabt %[acc1], %[b1], %[xp1], %[acc1]\n\t"
        "bne    1b\n\t"
        : [qs0] "+r" (qs0), [qs1] "+r" (qs1), [xb] "+r" (xb),
          [acc0] "+r" (acc0), [acc1] "+r" (acc1), [cnt] "+r" (cnt),
          [xp0] "=&r" (xp0), [xp1] "=&r" (xp1),
          [b0] "=&r" (b0), [b1] "=&r" (b1), [tmp] "=&r" (tmp)
        :
        : "cc", "memory"
    );
    *out0 = acc0;
    *out1 = acc1;
#else
    int32_t acc0 = -x_sum8;
    int32_t acc1 = -x_sum8;
    for (int j = 0; j < 16; j++) {
        uint8_t p0 = qs0[j];
        uint8_t p1 = qs1[j];
        int32_t x0 = (int32_t)xb[2 * j];
        int32_t x1 = (int32_t)xb[2 * j + 1];
        acc0 += (int32_t)(p0 & 0x0Fu) * x0 + (int32_t)(p0 >> 4) * x1;
        acc1 += (int32_t)(p1 & 0x0Fu) * x0 + (int32_t)(p1 >> 4) * x1;
    }
    *out0 = acc0;
    *out1 = acc1;
#endif
}

static inline int32_t dot32_1row_q4(const uint8_t *qs, const int16_t *xb,
                                    int32_t x_sum8) {
#if (defined(__ARM_ARCH_5TE__) || defined(__ARM_FEATURE_DSP)) && !defined(__thumb__)
    int32_t acc = -x_sum8;
    int32_t cnt = 8;
    int32_t xp0, xp1, b0, tmp;
    __asm__ volatile (
        "1:\n\t"
        "ldrh   %[b0], [%[qs]], #2\n\t"
        "ldr    %[xp0], [%[xb]], #4\n\t"
        "ldr    %[xp1], [%[xb]], #4\n\t"
        "and    %[tmp], %[b0], #15\n\t"
        "mov    %[b0], %[b0], lsr #4\n\t"
        "smlabb %[acc], %[tmp], %[xp0], %[acc]\n\t"
        "and    %[tmp], %[b0], #15\n\t"
        "mov    %[b0], %[b0], lsr #4\n\t"
        "smlabt %[acc], %[tmp], %[xp0], %[acc]\n\t"
        "and    %[tmp], %[b0], #15\n\t"
        "mov    %[b0], %[b0], lsr #4\n\t"
        "smlabb %[acc], %[tmp], %[xp1], %[acc]\n\t"
        "subs   %[cnt], %[cnt], #1\n\t"
        "smlabt %[acc], %[b0], %[xp1], %[acc]\n\t"
        "bne    1b\n\t"
        : [qs] "+r" (qs), [xb] "+r" (xb),
          [acc] "+r" (acc), [cnt] "+r" (cnt),
          [xp0] "=&r" (xp0), [xp1] "=&r" (xp1),
          [b0] "=&r" (b0), [tmp] "=&r" (tmp)
        :
        : "cc", "memory"
    );
    return acc;
#else
    int32_t acc = -x_sum8;
    for (int j = 0; j < 16; j++) {
        uint8_t p = qs[j];
        acc += (int32_t)(p & 0x0Fu) * (int32_t)xb[2 * j] +
               (int32_t)(p >> 4) * (int32_t)xb[2 * j + 1];
    }
    return acc;
#endif
}

/*
 * 1 weight row x 2 input vectors (batch-2 weight reuse): reads each 32-element
 * Q4Block from SDRAM once for two activation vectors simultaneously (10 regs).
 */
static inline void dot32_1row_2vec_q4(const uint8_t *qs,
                                      const int16_t *xb0, const int16_t *xb1,
                                      int32_t x0_sum8, int32_t x1_sum8,
                                      int32_t *out0, int32_t *out1) {
#if (defined(__ARM_ARCH_5TE__) || defined(__ARM_FEATURE_DSP)) && !defined(__thumb__)
    int32_t acc0 = -x0_sum8;
    int32_t acc1 = -x1_sum8;
    int32_t cnt = 8;
    int32_t xp0, xp1, b0, tmp;
    __asm__ volatile (
        "1:\n\t"
        "ldrh   %[b0], [%[qs]], #2\n\t"
        "ldr    %[xp0], [%[xb0]], #4\n\t"
        "ldr    %[xp1], [%[xb1]], #4\n\t"
        "and    %[tmp], %[b0], #15\n\t"
        "mov    %[b0], %[b0], lsr #4\n\t"
        "smlabb %[acc0], %[tmp], %[xp0], %[acc0]\n\t"
        "smlabb %[acc1], %[tmp], %[xp1], %[acc1]\n\t"
        "and    %[tmp], %[b0], #15\n\t"
        "mov    %[b0], %[b0], lsr #4\n\t"
        "smlabt %[acc0], %[tmp], %[xp0], %[acc0]\n\t"
        "smlabt %[acc1], %[tmp], %[xp1], %[acc1]\n\t"
        "ldr    %[xp0], [%[xb0]], #4\n\t"
        "ldr    %[xp1], [%[xb1]], #4\n\t"
        "and    %[tmp], %[b0], #15\n\t"
        "mov    %[b0], %[b0], lsr #4\n\t"
        "smlabb %[acc0], %[tmp], %[xp0], %[acc0]\n\t"
        "smlabb %[acc1], %[tmp], %[xp1], %[acc1]\n\t"
        "subs   %[cnt], %[cnt], #1\n\t"
        "smlabt %[acc0], %[b0], %[xp0], %[acc0]\n\t"
        "smlabt %[acc1], %[b0], %[xp1], %[acc1]\n\t"
        "bne    1b\n\t"
        : [qs] "+r" (qs), [xb0] "+r" (xb0), [xb1] "+r" (xb1),
          [acc0] "+r" (acc0), [acc1] "+r" (acc1), [cnt] "+r" (cnt),
          [xp0] "=&r" (xp0), [xp1] "=&r" (xp1),
          [b0] "=&r" (b0), [tmp] "=&r" (tmp)
        :
        : "cc", "memory"
    );
    *out0 = acc0;
    *out1 = acc1;
#else
    int32_t acc0 = -x0_sum8;
    int32_t acc1 = -x1_sum8;
    for (int j = 0; j < 16; j++) {
        uint8_t p = qs[j];
        int32_t lo = (int32_t)(p & 0x0Fu);
        int32_t hi = (int32_t)(p >> 4);
        acc0 += lo * (int32_t)xb0[2 * j] + hi * (int32_t)xb0[2 * j + 1];
        acc1 += lo * (int32_t)xb1[2 * j] + hi * (int32_t)xb1[2 * j + 1];
    }
    *out0 = acc0;
    *out1 = acc1;
#endif
}

/*
 * Matrix-vector product for NSQ4 (Q4_0) weights: out[d] = W_q4[d, n] * x_q8[n].
 * Uses 2-row tiling over unsigned nibbles u in [0..15] with precomputed
 * x_sum8 = 8 * sum(x_q8[0..31]) and pre-widened int16_t activations in L1 D-cache.
 */
__attribute__((noinline))
static void matmul_q4(float * __restrict out,
                      const Q8Vec * __restrict x,
                      const Q8Tensor * __restrict w,
                      int n, int d) {
    const int n_blocks = n / Q4_GROUP_SIZE;
    const int16_t * __restrict xq16_base = x->q16;
    const int32_t * __restrict xs = x->s;
    const int32_t * __restrict x_sum8 = x->sum8;
    const float post_scale = 1.0f / (127.0f * 16777216.0f);
    int r = 0;

    for (; r + 1 < d; r += 2) {
        const Q4Block *wb0 = w->q4 + (size_t)r * (size_t)n_blocks;
        const Q4Block *wb1 = wb0 + (size_t)n_blocks;
        int64_t acc0_q24 = 0;
        int64_t acc1_q24 = 0;

        for (int b = 0; b < n_blocks; b++) {
            int32_t xsb = xs[b];
            if (xsb == 0) {
                continue;
            }
            int32_t idot0 = 0;
            int32_t idot1 = 0;
            dot32_2row_q4(wb0[b].qs, wb1[b].qs,
                          xq16_base + b * Q4_GROUP_SIZE, x_sum8[b],
                          &idot0, &idot1);

            int32_t bs0 = (int32_t)(((int64_t)fp16_to_q24(wb0[b].d) * (int64_t)xsb) >> 16);
            int32_t bs1 = (int32_t)(((int64_t)fp16_to_q24(wb1[b].d) * (int64_t)xsb) >> 16);
            acc0_q24 += (int64_t)idot0 * (int64_t)bs0;
            acc1_q24 += (int64_t)idot1 * (int64_t)bs1;
        }

        out[r]     = (float)acc0_q24 * post_scale;
        out[r + 1] = (float)acc1_q24 * post_scale;
    }

    for (; r < d; r++) {
        const Q4Block *wb = w->q4 + (size_t)r * (size_t)n_blocks;
        int64_t acc_q24 = 0;

        for (int b = 0; b < n_blocks; b++) {
            int32_t xsb = xs[b];
            if (xsb == 0) {
                continue;
            }
            int32_t idot = dot32_1row_q4(wb[b].qs,
                                         xq16_base + b * Q4_GROUP_SIZE, x_sum8[b]);
            int32_t bs = (int32_t)(((int64_t)fp16_to_q24(wb[b].d) * (int64_t)xsb) >> 16);
            acc_q24 += (int64_t)idot * (int64_t)bs;
        }

        out[r] = (float)acc_q24 * post_scale;
    }
}

__attribute__((noinline))
static void matmul_q4_batch2(float * __restrict out0,
                             float * __restrict out1,
                             const Q8Vec * __restrict x0,
                             const Q8Vec * __restrict x1,
                             const Q8Tensor * __restrict w,
                             int n, int d) {
    const int n_blocks = n / Q4_GROUP_SIZE;
    const int16_t * __restrict xq0_base = x0->q16;
    const int16_t * __restrict xq1_base = x1->q16;
    const int32_t * __restrict xs0 = x0->s;
    const int32_t * __restrict xs1 = x1->s;
    const int32_t * __restrict x0_sum8 = x0->sum8;
    const int32_t * __restrict x1_sum8 = x1->sum8;
    const float post_scale = 1.0f / (127.0f * 16777216.0f);

    for (int r = 0; r < d; r++) {
        const Q4Block *wb = w->q4 + (size_t)r * (size_t)n_blocks;
        int64_t acc0_q24 = 0;
        int64_t acc1_q24 = 0;

        for (int b = 0; b < n_blocks; b++) {
            int32_t xs0b = xs0[b];
            int32_t xs1b = xs1[b];
            if (xs0b == 0 && xs1b == 0) {
                continue;
            }
            int32_t idot0 = 0, idot1 = 0;
            dot32_1row_2vec_q4(wb[b].qs,
                               xq0_base + b * Q4_GROUP_SIZE,
                               xq1_base + b * Q4_GROUP_SIZE,
                               x0_sum8[b], x1_sum8[b],
                               &idot0, &idot1);

            int64_t dq24 = (int64_t)fp16_to_q24(wb[b].d);
            int32_t bs0 = (int32_t)((dq24 * (int64_t)xs0b) >> 16);
            int32_t bs1 = (int32_t)((dq24 * (int64_t)xs1b) >> 16);
            acc0_q24 += (int64_t)idot0 * (int64_t)bs0;
            acc1_q24 += (int64_t)idot1 * (int64_t)bs1;
        }

        out0[r] = (float)acc0_q24 * post_scale;
        out1[r] = (float)acc1_q24 * post_scale;
    }
}

static inline void matmul_quant(float * __restrict out,
                                const Q8Vec * __restrict x,
                                const Q8Tensor * __restrict w,
                                int n, int d) {
    if (w->is_q4) {
        matmul_q4(out, x, w, n, d);
    } else {
        matmul_q8(out, x, w, n, d);
    }
}

static inline void matmul_quant_batch2(float * __restrict out0,
                                       float * __restrict out1,
                                       const Q8Vec * __restrict x0,
                                       const Q8Vec * __restrict x1,
                                       const Q8Tensor * __restrict w,
                                       int n, int d) {
    if (w->is_q4) {
        matmul_q4_batch2(out0, out1, x0, x1, w, n, d);
    } else {
        matmul_q8(out0, x0, w, n, d);
        matmul_q8(out1, x1, w, n, d);
    }
}

/* =========================================================================
 * Scalar Layer Ops (RMSNorm, Softmax, INT8 KV Cache, Forward Pass)
 * ========================================================================= */

static void rmsnorm_scaled(float *o, const float *x,
                           const float * __restrict weight, int size, float inv_size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss *= inv_size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

static void softmax(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        x[i] *= inv_sum;
    }
}

static void quantize_kv_vec(const float *src, int8_t *dst, float *scale_out, int n) {
    float vmax = 0.0f;
    for (int i = 0; i < n; i++) {
        float av = fabsf(src[i]);
        if (av > vmax) vmax = av;
    }
    if (vmax == 0.0f) {
        *scale_out = 0.0f;
        memset(dst, 0, (size_t)n);
        return;
    }
    *scale_out = vmax / 127.0f;
    float inv = 127.0f / vmax;
    for (int i = 0; i < n; i++) {
        float s = src[i] * inv;
        int32_t qv = (s >= 0.0f) ? (int32_t)(s + 0.5f) : (int32_t)(s - 0.5f);
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;
        dst[i] = (int8_t)qv;
    }
}

/* Run a single-token transformer forward pass at KV position `pos`, returning logits[vocab_size]. */
static float *forward(Model *m, RunState *s, int token, int pos) {
    Q8Header *p = &m->cfg;
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    int half_head = head_size / 2;
    int kv_dim = (dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    const float inv_sqrt_head = s->inv_sqrt_head;
    const float inv_dim = s->inv_dim;

    /* Embed input token directly from Q4 or Q8 embedding table. */
    dequantize_row(s->x, &m->token_emb, token, dim);

    const float *rope_cos = s->rope_cos + (size_t)pos * (size_t)half_head;
    const float *rope_sin = s->rope_sin + (size_t)pos * (size_t)half_head;

    for (int l = 0; l < p->n_layers; l++) {
        LayerWeights *lw;
        if (m->load_mode == LOAD_MODE_STREAMING) {
            if (!load_stream_layer(m, l)) {
                return s->logits;
            }
            lw = &m->layers[0];
        } else {
            lw = &m->layers[l];
        }

        /* Attention RMSNorm */
        rmsnorm_scaled(s->xb, s->x, lw->rms_att, dim, inv_dim);
        quantize_vec_q8(s->xb, &s->xq, dim);

        /* Q, K, V projections */
        matmul_quant(s->q, &s->xq, &lw->wq, dim, dim);
        matmul_quant(s->k, &s->xq, &lw->wk, dim, kv_dim);
        matmul_quant(s->v, &s->xq, &lw->wv, dim, kv_dim);

        /* RoPE rotation using precomputed cos/sin lookup table */
        for (int i = 0; i < dim; i += 2) {
            int head_dim = (i % head_size) >> 1;
            float fcr = rope_cos[head_dim];
            float fci = rope_sin[head_dim];
            int rotn = (i < kv_dim) ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float *vec = (v == 0) ? s->q : s->k;
                float v0 = vec[i];
                float v1 = vec[i + 1];
                vec[i]     = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        /* Store quantized INT8 K & V into KV cache */
        size_t layer_cache_off = (size_t)l * (size_t)p->seq_len * (size_t)kv_dim;
        size_t pos_cache_off   = layer_cache_off + (size_t)pos * (size_t)kv_dim;
        size_t scale_idx       = (size_t)l * (size_t)p->seq_len + (size_t)pos;
        quantize_kv_vec(s->k, s->key_cache + pos_cache_off, &s->key_scales[scale_idx], kv_dim);
        quantize_kv_vec(s->v, s->value_cache + pos_cache_off, &s->value_scales[scale_idx], kv_dim);

        /* Multi-head attention across 0..pos */
        for (int h = 0; h < p->n_heads; h++) {
            float *q = s->q + h * head_size;
            float *att = s->att + h * p->seq_len;
            int kv_head_off = (h / kv_mul) * head_size;

            for (int t = 0; t <= pos; t++) {
                const int8_t *k_t = s->key_cache + layer_cache_off +
                                    (size_t)t * (size_t)kv_dim + kv_head_off;
                float k_scale = s->key_scales[(size_t)l * (size_t)p->seq_len + (size_t)t];
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * (float)k_t[i];
                }
                att[t] = score * (k_scale * inv_sqrt_head);
            }

            softmax(att, pos + 1);

            float *xb = s->xb + h * head_size;
            memset(xb, 0, (size_t)head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const int8_t *v_t = s->value_cache + layer_cache_off +
                                    (size_t)t * (size_t)kv_dim + kv_head_off;
                float v_scale = s->value_scales[(size_t)l * (size_t)p->seq_len + (size_t)t];
                float a = att[t] * v_scale;
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * (float)v_t[i];
                }
            }
        }

        /* Output projection & residual connection */
        quantize_vec_q8(s->xb, &s->xq, dim);
        matmul_quant(s->xb2, &s->xq, &lw->wo, dim, dim);
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb2[i];
        }

        /* FFN RMSNorm */
        rmsnorm_scaled(s->xb, s->x, lw->rms_ffn, dim, inv_dim);
        quantize_vec_q8(s->xb, &s->xq, dim);

        /* SwiGLU FFN: w2(silu(w1(x)) * w3(x)) */
        matmul_quant(s->hb,  &s->xq, &lw->w1, dim, hidden_dim);
        matmul_quant(s->hb2, &s->xq, &lw->w3, dim, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            s->hb[i] = val * s->hb2[i];
        }

        quantize_vec_q8(s->hb, &s->xq, hidden_dim);
        matmul_quant(s->xb, &s->xq, &lw->w2, hidden_dim, dim);
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb[i];
        }
    }

    /* Final RMSNorm & classifier logits */
    rmsnorm_scaled(s->x, s->x, m->rms_final, dim, inv_dim);
    quantize_vec_q8(s->x, &s->xq, dim);
    matmul_quant(s->logits, &s->xq, m->wcls, dim, p->vocab_size);
    return s->logits;
}

/*
 * Run a causal 2-token batched forward pass at positions `pos` and `pos + 1`.
 * Reads every Q4Block weight matrix once across both tokens (cutting SDRAM
 * weight traffic by ~2x for batched prefill and speculative verification),
 * producing outputs bit-for-bit identical to two sequential forward() calls.
 */
static void forward_batch2(Model *m, RunState *s, int tok0, int tok1, int pos) {
    Q8Header *p = &m->cfg;
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    int half_head = head_size / 2;
    int kv_dim = (dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    const float inv_sqrt_head = s->inv_sqrt_head;
    const float inv_dim = s->inv_dim;

    dequantize_row(s->x,  &m->token_emb, tok0, dim);
    dequantize_row(s->x2, &m->token_emb, tok1, dim);

    const float *rope_cos0 = s->rope_cos + (size_t)pos * (size_t)half_head;
    const float *rope_sin0 = s->rope_sin + (size_t)pos * (size_t)half_head;
    const float *rope_cos1 = rope_cos0 + (size_t)half_head;
    const float *rope_sin1 = rope_sin0 + (size_t)half_head;

    for (int l = 0; l < p->n_layers; l++) {
        LayerWeights *lw;
        if (m->load_mode == LOAD_MODE_STREAMING) {
            if (!load_stream_layer(m, l)) {
                return;
            }
            lw = &m->layers[0];
        } else {
            lw = &m->layers[l];
        }

        rmsnorm_scaled(s->xb,    s->x,  lw->rms_att, dim, inv_dim);
        rmsnorm_scaled(s->xb_b2, s->x2, lw->rms_att, dim, inv_dim);
        quantize_vec_q8(s->xb,    &s->xq,  dim);
        quantize_vec_q8(s->xb_b2, &s->xq2, dim);

        matmul_quant_batch2(s->q, s->q2, &s->xq, &s->xq2, &lw->wq, dim, dim);
        matmul_quant_batch2(s->k, s->k2, &s->xq, &s->xq2, &lw->wk, dim, kv_dim);
        matmul_quant_batch2(s->v, s->v2, &s->xq, &s->xq2, &lw->wv, dim, kv_dim);

        for (int i = 0; i < dim; i += 2) {
            int head_dim = (i % head_size) >> 1;
            float c0 = rope_cos0[head_dim], s0 = rope_sin0[head_dim];
            float c1 = rope_cos1[head_dim], s1 = rope_sin1[head_dim];
            float q0a = s->q[i], q0b = s->q[i + 1];
            s->q[i]     = q0a * c0 - q0b * s0;
            s->q[i + 1] = q0a * s0 + q0b * c0;
            float q1a = s->q2[i], q1b = s->q2[i + 1];
            s->q2[i]     = q1a * c1 - q1b * s1;
            s->q2[i + 1] = q1a * s1 + q1b * c1;
            if (i < kv_dim) {
                float k0a = s->k[i], k0b = s->k[i + 1];
                s->k[i]     = k0a * c0 - k0b * s0;
                s->k[i + 1] = k0a * s0 + k0b * c0;
                float k1a = s->k2[i], k1b = s->k2[i + 1];
                s->k2[i]     = k1a * c1 - k1b * s1;
                s->k2[i + 1] = k1a * s1 + k1b * c1;
            }
        }

        size_t layer_cache_off = (size_t)l * (size_t)p->seq_len * (size_t)kv_dim;
        size_t pos0_cache_off  = layer_cache_off + (size_t)pos * (size_t)kv_dim;
        size_t pos1_cache_off  = pos0_cache_off + (size_t)kv_dim;
        size_t scale0_idx      = (size_t)l * (size_t)p->seq_len + (size_t)pos;
        size_t scale1_idx      = scale0_idx + 1u;
        quantize_kv_vec(s->k,  s->key_cache   + pos0_cache_off, &s->key_scales[scale0_idx],   kv_dim);
        quantize_kv_vec(s->v,  s->value_cache + pos0_cache_off, &s->value_scales[scale0_idx], kv_dim);
        quantize_kv_vec(s->k2, s->key_cache   + pos1_cache_off, &s->key_scales[scale1_idx],   kv_dim);
        quantize_kv_vec(s->v2, s->value_cache + pos1_cache_off, &s->value_scales[scale1_idx], kv_dim);

        for (int h = 0; h < p->n_heads; h++) {
            float *q0 = s->q  + h * head_size;
            float *q1 = s->q2 + h * head_size;
            float *att0 = s->att  + h * p->seq_len;
            float *att1 = s->att2 + h * p->seq_len;
            int kv_head_off = (h / kv_mul) * head_size;

            for (int t = 0; t <= pos; t++) {
                const int8_t *k_t = s->key_cache + layer_cache_off +
                                    (size_t)t * (size_t)kv_dim + kv_head_off;
                float k_scale = s->key_scales[(size_t)l * (size_t)p->seq_len + (size_t)t];
                float factor = k_scale * inv_sqrt_head;
                float sc0 = 0.0f;
                float sc1 = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    float kv = (float)k_t[i];
                    sc0 += q0[i] * kv;
                    sc1 += q1[i] * kv;
                }
                att0[t] = sc0 * factor;
                att1[t] = sc1 * factor;
            }
            {
                const int8_t *k_t = s->key_cache + pos1_cache_off + kv_head_off;
                float k_scale = s->key_scales[scale1_idx];
                float sc1 = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    sc1 += q1[i] * (float)k_t[i];
                }
                att1[pos + 1] = sc1 * (k_scale * inv_sqrt_head);
            }

            softmax(att0, pos + 1);
            softmax(att1, pos + 2);

            float *xb0 = s->xb    + h * head_size;
            float *xb1 = s->xb_b2 + h * head_size;
            memset(xb0, 0, (size_t)head_size * sizeof(float));
            memset(xb1, 0, (size_t)head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const int8_t *v_t = s->value_cache + layer_cache_off +
                                    (size_t)t * (size_t)kv_dim + kv_head_off;
                float v_scale = s->value_scales[(size_t)l * (size_t)p->seq_len + (size_t)t];
                float a0 = att0[t] * v_scale;
                float a1 = att1[t] * v_scale;
                for (int i = 0; i < head_size; i++) {
                    float vv = (float)v_t[i];
                    xb0[i] += a0 * vv;
                    xb1[i] += a1 * vv;
                }
            }
            {
                const int8_t *v_t = s->value_cache + pos1_cache_off + kv_head_off;
                float v_scale = s->value_scales[scale1_idx];
                float a1 = att1[pos + 1] * v_scale;
                for (int i = 0; i < head_size; i++) {
                    xb1[i] += a1 * (float)v_t[i];
                }
            }
        }

        quantize_vec_q8(s->xb,    &s->xq,  dim);
        quantize_vec_q8(s->xb_b2, &s->xq2, dim);
        matmul_quant_batch2(s->xb2, s->xb2_b2, &s->xq, &s->xq2, &lw->wo, dim, dim);
        for (int i = 0; i < dim; i++) {
            s->x[i]  += s->xb2[i];
            s->x2[i] += s->xb2_b2[i];
        }

        rmsnorm_scaled(s->xb,    s->x,  lw->rms_ffn, dim, inv_dim);
        rmsnorm_scaled(s->xb_b2, s->x2, lw->rms_ffn, dim, inv_dim);
        quantize_vec_q8(s->xb,    &s->xq,  dim);
        quantize_vec_q8(s->xb_b2, &s->xq2, dim);

        matmul_quant_batch2(s->hb,  s->hb_b2,  &s->xq, &s->xq2, &lw->w1, dim, hidden_dim);
        matmul_quant_batch2(s->hb2, s->hb2_b2, &s->xq, &s->xq2, &lw->w3, dim, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            float v0 = s->hb[i];
            v0 *= (1.0f / (1.0f + expf(-v0)));
            s->hb[i] = v0 * s->hb2[i];

            float v1 = s->hb_b2[i];
            v1 *= (1.0f / (1.0f + expf(-v1)));
            s->hb_b2[i] = v1 * s->hb2_b2[i];
        }

        quantize_vec_q8(s->hb,    &s->xq,  hidden_dim);
        quantize_vec_q8(s->hb_b2, &s->xq2, hidden_dim);
        matmul_quant_batch2(s->xb, s->xb_b2, &s->xq, &s->xq2, &lw->w2, hidden_dim, dim);
        for (int i = 0; i < dim; i++) {
            s->x[i]  += s->xb[i];
            s->x2[i] += s->xb_b2[i];
        }
    }

    rmsnorm_scaled(s->x,  s->x,  m->rms_final, dim, inv_dim);
    rmsnorm_scaled(s->x2, s->x2, m->rms_final, dim, inv_dim);
    quantize_vec_q8(s->x,  &s->xq,  dim);
    quantize_vec_q8(s->x2, &s->xq2, dim);
    matmul_quant_batch2(s->logits, s->logits2, &s->xq, &s->xq2, m->wcls, dim, p->vocab_size);
}

static int argmax(const float *v, int n) {
    int best_i = 0;
    float best_v = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > best_v) {
            best_v = v[i];
            best_i = i;
        }
    }
    return best_i;
}

/* =========================================================================
 * BPE Tokenizer & Clean Byte-Token Decoding
 * ========================================================================= */

static int compare_tokens(const void *a, const void *b) {
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

static int str_lookup(const char *str, const TokenIndex *sorted_vocab, int vocab_size) {
    TokenIndex key = { (char *)str, 0 };
    TokenIndex *res = (TokenIndex *)bsearch(&key, sorted_vocab, (size_t)vocab_size,
                                           sizeof(TokenIndex), compare_tokens);
    return res ? res->id : -1;
}

static void free_tokenizer(Tokenizer *t) {
    free(t->arena);
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
    free(t->merge_buf);
    memset(t, 0, sizeof(*t));
}

static void build_stem_draft_table(const Tokenizer *t);

static int load_tokenizer(const char *path, Tokenizer *t, int vocab_size) {
    memset(t, 0, sizeof(*t));
    t->vocab_size = vocab_size;
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
        t->byte_to_id[i] = -1;
    }

    FILE *f = fopen(path, "rb");
    if (!f) {
        return 0;
    }

    if (!read_exact(f, &t->max_token_length, sizeof(int32_t))) {
        fclose(f);
        return 0;
    }

    /* Read all (float score, int32 len, char[len]) entries into one string arena. */
    long data_start = ftell(f);
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    fseek(f, data_start, SEEK_SET);
    size_t arena_cap = (size_t)(file_size - data_start) + (size_t)vocab_size;

    t->arena = (char *)malloc(arena_cap);
    t->vocab = (char **)malloc((size_t)vocab_size * sizeof(char *));
    t->vocab_scores = (float *)malloc((size_t)vocab_size * sizeof(float));
    t->sorted_vocab = (TokenIndex *)malloc((size_t)vocab_size * sizeof(TokenIndex));
    t->merge_buf_cap = (size_t)t->max_token_length * 2 + 4;
    t->merge_buf = (char *)malloc(t->merge_buf_cap);
    if (!t->arena || !t->vocab || !t->vocab_scores ||
        !t->sorted_vocab || !t->merge_buf) {
        fclose(f);
        free_tokenizer(t);
        return 0;
    }

    size_t arena_pos = 0;
    for (int i = 0; i < vocab_size; i++) {
        int32_t len = 0;
        if (!read_exact(f, &t->vocab_scores[i], sizeof(float)) ||
            !read_exact(f, &len, sizeof(int32_t)) || len < 0) {
            fclose(f);
            free_tokenizer(t);
            return 0;
        }
        t->vocab[i] = t->arena + arena_pos;
        if (!read_exact(f, t->vocab[i], (size_t)len)) {
            fclose(f);
            free_tokenizer(t);
            return 0;
        }
        t->vocab[i][len] = '\0';
        arena_pos += (size_t)len + 1;

        t->sorted_vocab[i].str = t->vocab[i];
        t->sorted_vocab[i].id = i;
    }
    fclose(f);

    qsort(t->sorted_vocab, (size_t)vocab_size, sizeof(TokenIndex), compare_tokens);

    if (vocab_size > 8 &&
        strcmp(t->vocab[USER_TAG_ID], "<|user|>") == 0 &&
        strcmp(t->vocab[ASSISTANT_TAG_ID], "<|assistant|>") == 0 &&
        strcmp(t->vocab[7], CALC_OPEN_TAG) == 0 &&
        strcmp(t->vocab[8], CALC_CLOSE_TAG) == 0) {
        t->is_chat_v12 = 1;
    }
    for (int i = 0; i < vocab_size; i++) {
        if (t->vocab[i][0] != '\0' && t->vocab[i][1] == '\0') {
            unsigned char b = (unsigned char)t->vocab[i][0];
            if (t->byte_to_id[b] == -1) {
                t->byte_to_id[b] = i;
            }
        } else if (strcmp(t->vocab[i], "<0x00>") == 0 && t->byte_to_id[0] == -1) {
            t->byte_to_id[0] = i;
        }
    }
    build_stem_draft_table(t);
    return 1;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

/* Parse a SentencePiece byte token "<0xHH>" without relying on sscanf %hhX. */
static int parse_hex_byte(const char *s, unsigned char *out) {
    if (s[0] == '<' && s[1] == '0' && (s[2] == 'x' || s[2] == 'X') && s[5] == '>') {
        int hi = hex_nibble(s[3]);
        int lo = hex_nibble(s[4]);
        if (hi >= 0 && lo >= 0) {
            *out = (unsigned char)((hi << 4) | lo);
            return 1;
        }
    }
    return 0;
}

static const char *decode_token(const Tokenizer *t, int prev_token, int token) {
    const char *piece = t->vocab[token];
    if (!t->is_chat_v12 && prev_token == 1 && piece[0] == ' ') {
        piece++;
    }
    unsigned char byte_val = 0;
    if (parse_hex_byte(piece, &byte_val)) {
        piece = (const char *)&t->byte_pieces[byte_val * 2];
    }
    return piece;
}

/*
 * Convert decoded token text into printable ASCII + valid UTF-8 bytes (0x80..0xF4),
 * expanding <0xHH> byte tokens so French accents render cleanly as 5x7 glyphs.
 */
static void sanitize_piece_ascii(const char *piece, char *out, size_t cap) {
    size_t out_len = 0;

    for (size_t i = 0; piece[i] != '\0'; ) {
        unsigned char byte_val = 0;
        if (piece[i] == '<' && strlen(piece + i) >= 6 &&
            parse_hex_byte(piece + i, &byte_val)) {
            i += 6;
        } else {
            byte_val = (unsigned char)piece[i++];
        }

        if (byte_val == '\t') {
            if (out_len + 2 < cap) {
                out[out_len++] = ' ';
                out[out_len++] = ' ';
            }
        } else if (byte_val == '\n' ||
                   (byte_val >= 0x20u && byte_val <= 0x7Eu) ||
                   (byte_val >= 0x80u && byte_val <= 0xF4u)) {
            if (out_len + 1 < cap) {
                out[out_len++] = (char)byte_val;
            }
        }
    }
    out[out_len] = '\0';
}

/*
 * Encode text into token IDs using greedy BPE merges.
 * Uses Tokenizer.merge_buf (no per-call heap allocations).
 */
static int encode_text(const Tokenizer *t, const char *text, int bos,
                       int add_dummy_prefix, int *tokens, int max_tokens) {
    int n_tokens = 0;
    if (bos && n_tokens < max_tokens) {
        tokens[n_tokens++] = 1;
    }

    char *str_buf = t->merge_buf;
    size_t buf_len = t->merge_buf_cap;

    if (t->is_chat_v12) {
        const char *c = text;
        while (*c != '\0' && n_tokens < max_tokens) {
            int matched = 0;
            for (int sid = 0; sid <= 8; sid++) {
                const char *sp = t->vocab[sid];
                size_t slen = strlen(sp);
                if (slen > 0 && strncmp(c, sp, slen) == 0) {
                    tokens[n_tokens++] = sid;
                    c += slen;
                    matched = 1;
                    break;
                }
            }
            if (!matched) {
                unsigned char b = (unsigned char)*c;
                int bid = t->byte_to_id[b];
                if (bid != -1) {
                    tokens[n_tokens++] = bid;
                }
                c++;
            }
        }
    } else {
        if (add_dummy_prefix && text[0] != '\0') {
            int dummy = str_lookup(" ", t->sorted_vocab, t->vocab_size);
            if (dummy != -1 && n_tokens < max_tokens) {
                tokens[n_tokens++] = dummy;
            }
        }

        size_t str_len = 0;
        for (const char *c = text; *c != '\0'; c++) {
            if (((unsigned char)*c & 0xC0) != 0x80) {
                str_len = 0;
            }
            if (str_len + 2 <= buf_len) {
                str_buf[str_len++] = *c;
                str_buf[str_len] = '\0';
            }

            if (((unsigned char)*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
                continue;
            }

            int id = str_lookup(str_buf, t->sorted_vocab, t->vocab_size);
            if (id != -1 && n_tokens < max_tokens) {
                tokens[n_tokens++] = id;
            } else {
                for (size_t i = 0; i < str_len && n_tokens < max_tokens; i++) {
                    tokens[n_tokens++] = (unsigned char)str_buf[i] + 3;
                }
            }
            str_len = 0;
        }
    }

    /* Greedy BPE merges */
    for (;;) {
        float best_score = -1e10f;
        int best_id = -1;
        int best_idx = -1;

        for (int i = 0; i < n_tokens - 1; i++) {
            if (t->is_chat_v12 && (tokens[i] <= 8 || tokens[i + 1] <= 8)) {
                continue;
            }
            snprintf(str_buf, buf_len, "%s%s",
                     t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(str_buf, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break;
        }
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < n_tokens - 1; i++) {
            tokens[i] = tokens[i + 1];
        }
        n_tokens--;
    }

    return n_tokens;
}

/* =========================================================================
 * Static ~16 KB STEM N-Gram / Suffix Speculative Draft Table
 * ========================================================================= */

#define DRAFT_TABLE_SIZE 2048 /* 2048 * 8 B = 16,384 bytes (16 KB) */

typedef struct {
    uint16_t k0;
    uint16_t k1;
    uint16_t next;
    uint8_t  hits;
    uint8_t  valid; /* 0 = empty, 1 = active */
} DraftEntry;

typedef char draft_table_size_check[
    (sizeof(DraftEntry) == 8 && DRAFT_TABLE_SIZE * sizeof(DraftEntry) == 16384) ? 1 : -1
] __attribute__((unused));

static DraftEntry g_draft_tbl[DRAFT_TABLE_SIZE] __attribute__((aligned(32)));
static int g_disable_speculative = 0;
static int g_last_spec_hits = 0;

static uint32_t draft_hash(uint16_t k0, uint16_t k1) {
    uint32_t h = ((uint32_t)k0 * 2654435761u) ^ ((uint32_t)k1 * 2246822519u);
    return (h ^ (h >> 11)) & (DRAFT_TABLE_SIZE - 1u);
}

static void draft_insert(uint16_t k0, uint16_t k1, uint16_t next) {
    if (k1 <= 2 || next <= 2 || k1 == USER_TAG_ID || next == USER_TAG_ID) {
        return;
    }
    uint32_t idx = draft_hash(k0, k1);
    for (uint32_t p = 0; p < 16u; p++) {
        DraftEntry *e = &g_draft_tbl[(idx + p) & (DRAFT_TABLE_SIZE - 1u)];
        if (!e->valid) {
            e->k0 = k0;
            e->k1 = k1;
            e->next = next;
            e->hits = 1;
            e->valid = 1;
            return;
        }
        if (e->k0 == k0 && e->k1 == k1) {
            if (e->next == next && e->hits < 250u) {
                e->hits++;
            }
            return;
        }
    }
}

static int stem_draft_lookup(int prev_tok, int cur_tok) {
    if (prev_tok < 0 || cur_tok <= 2 || prev_tok > 65535 || cur_tok > 65535) {
        return 0;
    }
    uint16_t k0 = (uint16_t)prev_tok;
    uint16_t k1 = (uint16_t)cur_tok;
    uint32_t idx = draft_hash(k0, k1);
    for (uint32_t p = 0; p < 16u; p++) {
        const DraftEntry *e = &g_draft_tbl[(idx + p) & (DRAFT_TABLE_SIZE - 1u)];
        if (!e->valid) {
            break;
        }
        if (e->k0 == k0 && e->k1 == k1) {
            return (int)e->next;
        }
    }
    return 0;
}

static void build_stem_draft_table(const Tokenizer *t) {
    memset(g_draft_tbl, 0, sizeof(g_draft_tbl));
    if (!t || !t->vocab || t->vocab_size <= 8) {
        return;
    }

    static const char *const phrases[] = {
        "Convert ",
        "Convertis ",
        " / 1000 A.",
        " = <calc>",
        "<cas>diff(",
        "<cas>integrate(",
        "<cas>solve(",
        "<cas>factor(",
        "<cas>expand(",
        "<cas>abs(",
        "<cas>angle(",
        "<plot>",
        "</calc>",
        "</cas>",
        "</plot>",
        "By Ohm's law, ",
        "Par la loi d'Ohm, ",
        "I = V / R = <calc>",
        "R = V / I = <calc>",
        "I = U / R = <calc>",
        "R = U / I = <calc>",
        "Power P = V * I = <calc>",
        "Puissance P = U * I = <calc>",
        "Using CAS: <cas>diff(",
        "Using CAS: <cas>integrate(",
        "Using CAS: <cas>solve(",
        "Using CAS: <cas>factor(",
        "Using CAS: <cas>expand(",
        "Par le CAS : <cas>diff(",
        "Par le CAS : <cas>integrate(",
        "Par le CAS : <cas>solve(",
        "Par le CAS : <cas>factor(",
        "Par le CAS : <cas>expand(",
        "Polar form of ",
        "Forme polaire de ",
        "magnitude r = <cas>abs(",
        "angle theta = <cas>angle(",
        "module r = <cas>abs(",
        "argument theta = <cas>angle(",
        "Here is the graph of f(x) = ",
        "Voici la courbe de f(x) = ",
        "In free fall from rest (g = 9.81 m/s^2), ",
        "En chute libre sans vitesse initiale (g = 9.81 m/s^2), ",
        "With g = 9.81 m/s^2, ",
        "Avec g = 9.81 m/s^2, ",
        "Step 1: ",
        "Step 2: ",
        "Step 3: ",
        "Etape 1 : ",
        "Etape 2 : ",
        "Etape 3 : ",
        " ohm.",
        " m/s^2"
    };

    int toks[64];
    int n_phrases = (int)(sizeof(phrases) / sizeof(phrases[0]));
    for (int i = 0; i < n_phrases; i++) {
        int n = encode_text(t, phrases[i], 0, 0, toks, 64);
        for (int j = 0; j + 2 < n; j++) {
            if (toks[j] >= 0 && toks[j] <= 65535 &&
                toks[j + 1] >= 0 && toks[j + 1] <= 65535 &&
                toks[j + 2] >= 0 && toks[j + 2] <= 65535) {
                draft_insert((uint16_t)toks[j], (uint16_t)toks[j + 1], (uint16_t)toks[j + 2]);
            }
        }
    }
    /* High-confidence <assistant> opening triggers */
    if (t->is_chat_v12) {
        static const char *const starters[] = {
            "<|assistant|>Using CAS: <cas>",
            "<|assistant|>Par le CAS : <cas>",
            "<|assistant|>Here is the graph of f(x) = ",
            "<|assistant|>Voici la courbe de f(x) = ",
            "<|assistant|>Polar form of ",
            "<|assistant|>Forme polaire de "
        };
        for (int i = 0; i < (int)(sizeof(starters) / sizeof(starters[0])); i++) {
            int n = encode_text(t, starters[i], 0, 0, toks, 64);
            for (int j = 0; j + 2 < n; j++) {
                draft_insert((uint16_t)toks[j], (uint16_t)toks[j + 1], (uint16_t)toks[j + 2]);
            }
        }
    }
}

/* =========================================================================
 * Extended Real Math Evaluator Wrappers (backed by cas_bridge.c)
 * ========================================================================= */

/*
 * Evaluate an ASCII arithmetic/scientific expression via cas_bridge's shared
 * parser (`+`, `-`, `*`, `/`, `^`, trig, log, sqrt, pi, e).
 */
static double eval_math_expr(const char *expr, int *err) {
    return nspire_eval_expr(expr, 0.0, 0, err);
}

static void format_calc_result(double val, char *buf, size_t cap) {
    nspire_format_num(val, buf, cap);
}

/* =========================================================================
 * Generation Loop with <calc>, <cas>, and <plot> Tag State Machine
 * ========================================================================= */

typedef enum {
    TAG_STATE_NORMAL = 0,
    TAG_STATE_IN_CALC = 1,
    TAG_STATE_IN_CAS = 2,
    TAG_STATE_IN_PLOT = 3
} TagState;

static void append_tail(char *tail, size_t cap, const char *s) {
    size_t tlen = strlen(tail);
    size_t slen = strlen(s);
    if (slen >= cap - 1) {
        memcpy(tail, s + slen - (cap - 1), cap - 1);
        tail[cap - 1] = '\0';
        return;
    }
    if (tlen + slen >= cap) {
        size_t drop = (tlen + slen) - (cap - 1);
        memmove(tail, tail + drop, tlen - drop);
        tlen -= drop;
    }
    memcpy(tail + tlen, s, slen);
    tail[tlen + slen] = '\0';
}

static int is_stop_token(const Tokenizer *tok, int token_id) {
    if (token_id <= 0 || token_id >= tok->vocab_size) {
        return 1;
    }
    if (token_id == BOS_ID || token_id == EOS_ID) {
        return 1;
    }
    if (tok->is_chat_v12 &&
        (token_id == USER_TAG_ID || token_id == ASSISTANT_TAG_ID || token_id == SYSTEM_TAG_ID)) {
        return 1;
    }
    return strstr(tok->vocab[token_id], EOS_TOKEN_TEXT) != NULL ||
           strcmp(tok->vocab[token_id], "<eos>") == 0;
}

static int is_stop_piece(const char *piece) {
    return strstr(piece, EOS_TOKEN_TEXT) != NULL ||
           strstr(piece, "<eos>") != NULL ||
           strstr(piece, "<|user|>") != NULL ||
           strstr(piece, "\nQ:") != NULL;
}

static int has_stop_sequence(const char *tail) {
    return strstr(tail, EOS_TOKEN_TEXT) != NULL ||
           strstr(tail, "\n\n") != NULL ||
           strstr(tail, "\nQ:") != NULL;
}

static int suffix_tag_prefix_len(const char *s, size_t slen) {
    static const char *const tags[3] = { CALC_OPEN_TAG, PLOT_OPEN_TAG, CAS_OPEN_TAG };
    int best = 0;
    for (int t = 0; t < 3; t++) {
        size_t tlen = strlen(tags[t]);
        for (int k = (int)tlen - 1; k >= 1; k--) {
            if (slen >= (size_t)k && memcmp(s + slen - k, tags[t], (size_t)k) == 0) {
                if (k > best) best = k;
                break;
            }
        }
    }
    return best;
}

static int contains_any_open_tag(const char *s) {
    return strstr(s, CALC_OPEN_TAG) != NULL ||
           strstr(s, CAS_OPEN_TAG) != NULL ||
           strstr(s, PLOT_OPEN_TAG) != NULL;
}

static char *find_earliest_open_tag(char *s, TagState *out_state, const char **out_tag) {
    static const struct {
        const char *tag;
        TagState    state;
    } table[3] = {
        { CALC_OPEN_TAG, TAG_STATE_IN_CALC },
        { CAS_OPEN_TAG,  TAG_STATE_IN_CAS  },
        { PLOT_OPEN_TAG, TAG_STATE_IN_PLOT }
    };
    char *best = NULL;
    for (int i = 0; i < 3; i++) {
        char *hit = strstr(s, table[i].tag);
        if (hit != NULL && (best == NULL || hit < best)) {
            best = hit;
            *out_state = table[i].state;
            *out_tag = table[i].tag;
        }
    }
    return best;
}

/*
 * Handle a newly sampled piece while in TAG_STATE_NORMAL.
 * Buffers partial "<calc"/"<cas"/"<plot" prefixes so raw tags never flash inside UI bubbles.
 * Returns 1 to continue generation, 0 if a stop sequence or nested-tag loop fired.
 */
static int handle_normal_piece(UIState *ui, int ai_idx, const char *piece,
                               TagState *tag_state, char *tail_buf,
                               size_t tail_cap, char *pending_tag,
                               size_t pending_cap, char *expr_buf,
                               size_t expr_buf_cap, size_t *expr_len) {
    char clean[128];
    sanitize_piece_ascii(piece, clean, sizeof(clean));
    if (clean[0] == '\0') {
        ui_render(ui);
        return 1;
    }

    append_tail(tail_buf, tail_cap, clean);
    if (has_stop_sequence(tail_buf)) {
        return 0;
    }
    if (strcmp(clean, CALC_CLOSE_TAG) == 0 ||
        strcmp(clean, CAS_CLOSE_TAG) == 0 ||
        strcmp(clean, PLOT_CLOSE_TAG) == 0) {
        ui_render(ui);
        return 1;
    }

    char work[160];
    snprintf(work, sizeof(work), "%s%s", pending_tag, clean);
    pending_tag[0] = '\0';

    TagState next_state = TAG_STATE_NORMAL;
    const char *open_tag = NULL;
    char *open = find_earliest_open_tag(work, &next_state, &open_tag);
    if (open != NULL) {
        *open = '\0';
        if (work[0] != '\0') {
            ui_msg_append_text(ui, ai_idx, work);
        }
        const char *after = open + strlen(open_tag);
        /* Nested opening tag emitted inside the same chunk: abort degenerate loop cleanly. */
        if (contains_any_open_tag(after)) {
            ui_msg_set_calc_pending(ui, ai_idx, 0);
            ui_msg_append_text(ui, ai_idx, " [loop stopped]");
            *tag_state = TAG_STATE_NORMAL;
            *expr_len = 0;
            expr_buf[0] = '\0';
            tail_buf[0] = '\0';
            ui_render(ui);
            return 0;
        }

        *tag_state = next_state;
        *expr_len = 0;
        expr_buf[0] = '\0';
        if (next_state != TAG_STATE_IN_PLOT) {
            ui_msg_set_calc_pending(ui, ai_idx, 1);
        }

        if (*after != '\0') {
            size_t alen = strlen(after);
            size_t max_keep = (expr_buf_cap > 1) ? (expr_buf_cap - 1) : 0;
            if (alen > CALC_MAX_EXPR + 8) alen = CALC_MAX_EXPR + 8;
            if (alen > max_keep) alen = max_keep;
            memcpy(expr_buf, after, alen);
            expr_buf[alen] = '\0';
            *expr_len = alen;
        }
        tail_buf[0] = '\0';
        ui_render(ui);
        return 1;
    }

    size_t wlen = strlen(work);
    int hold = suffix_tag_prefix_len(work, wlen);
    if (hold > 0 && (size_t)hold < pending_cap) {
        memcpy(pending_tag, work + wlen - hold, (size_t)hold);
        pending_tag[hold] = '\0';
        work[wlen - hold] = '\0';
    }
    if (work[0] != '\0') {
        ui_msg_append_text(ui, ai_idx, work);
    }
    ui_render(ui);
    return 1;
}

static void update_live_tok_status(UIState *ui, const NspireTimer *timer,
                                   int gen_count, int aborted) {
    char st_buf[32];
    if (gen_count <= 0) {
        snprintf(st_buf, sizeof(st_buf), "%s", aborted ? "STOP 0.00 tok/s" : "GEN.. [ESC]");
    } else {
        uint64_t tok_s_x100 = nspire_timer_tok_s_x100(timer, gen_count);
        snprintf(st_buf, sizeof(st_buf), "%s%lu.%02lu tok/s",
                 aborted ? "STOP " : "",
                 (unsigned long)(tok_s_x100 / 100ULL),
                 (unsigned long)(tok_s_x100 % 100ULL));
    }
    ui_set_status(ui, st_buf);
}

static char g_last_math_expr[160];

static void record_last_math_expr(const char *expr) {
    if (!expr || expr[0] == '\0') return;
    char norm[160];
    ui_normalize_to_ascii(expr, norm, sizeof(norm));
    size_t st = 0;
    while (norm[st] != '\0' && isspace((unsigned char)norm[st])) st++;
    if (st > 0) memmove(norm, norm + st, strlen(norm + st) + 1);
    size_t n = strlen(norm);
    while (n > 0 && isspace((unsigned char)norm[n - 1])) norm[--n] = '\0';
    if (norm[0] == '\0') return;
    if (strcmp(norm, "ERR") == 0 || strchr(norm, '=') != NULL ||
        strstr(norm, "deg") != NULL || strstr(norm, "rad") != NULL ||
        strstr(norm, "ERR") != NULL || strstr(norm, "err") != NULL ||
        strstr(norm, "unsupported") != NULL || strstr(norm, "solution") != NULL) {
        return;
    }
    if (ui_can_plot(norm)) {
        snprintf(g_last_math_expr, sizeof(g_last_math_expr), "%s", norm);
    }
}

/*
 * Resolve a closed <calc>, <cas>, or <plot> span, update the AI bubble UI, and
 * feed the tool result back through forward() so the KV cache stays in sync.
 */
static float *resolve_and_inject_tag(Model *m, RunState *s, const Tokenizer *tok,
                                     UIState *ui, int ai_idx, TagState kind,
                                     const char *expr, int *pos, int steps,
                                     int *prev_token, int *last_token, int *aborted) {
    char inject_str[128];
    char norm_expr[CALC_MAX_EXPR + 32];
    ui_normalize_to_ascii(expr, norm_expr, sizeof(norm_expr));

    if (kind == TAG_STATE_IN_CALC) {
        int err = 0;
        double res = eval_math_expr(norm_expr, &err);
        char val_str[32];
        if (err == 0) {
            format_calc_result(res, val_str, sizeof(val_str));
        } else {
            snprintf(val_str, sizeof(val_str), "ERR");
        }
        ui_msg_add_calc(ui, ai_idx, norm_expr, val_str);
        snprintf(inject_str, sizeof(inject_str), " = %s%s", val_str, CALC_CLOSE_TAG);
    } else if (kind == TAG_STATE_IN_CAS) {
        char val_str[UI_CALC_RES_CAP];
        int cas_ok = cas_eval(norm_expr, val_str, sizeof(val_str));
        if (!cas_ok && val_str[0] == '\0') {
            snprintf(val_str, sizeof(val_str), "ERR");
        } else if (cas_ok) {
            record_last_math_expr(val_str);
        }
        ui_msg_add_cas(ui, ai_idx, norm_expr, val_str);
        snprintf(inject_str, sizeof(inject_str), "%s", CAS_CLOSE_TAG);
    } else {
        if (!ui_msg_set_plot(ui, ai_idx, norm_expr)) {
            ui_msg_append_text(ui, ai_idx, " [plot err]");
        } else if (ai_idx >= 0 && ai_idx < ui->msg_count && ui->msgs[ai_idx].plot.active) {
            record_last_math_expr(ui->msgs[ai_idx].plot.expr);
        }
        snprintf(inject_str, sizeof(inject_str), "%s", PLOT_CLOSE_TAG);
    }
    ui_render(ui);

    int inject_tokens[96];
    int n_inj = encode_text(tok, inject_str, 0, 0, inject_tokens, 96);
    float *logits = NULL;

    for (int i = 0; i < n_inj && *pos < steps; ) {
        if (ui_check_gen_keys(ui)) {
            *aborted = 1;
            break;
        }
        if (!g_disable_speculative && i + 1 < n_inj && *pos + 1 < steps) {
            forward_batch2(m, s, inject_tokens[i], inject_tokens[i + 1], *pos);
            logits = s->logits2;
            *prev_token = inject_tokens[i];
            *last_token = inject_tokens[i + 1];
            *pos += 2;
            i += 2;
        } else {
            logits = forward(m, s, inject_tokens[i], *pos);
            *prev_token = *last_token;
            *last_token = inject_tokens[i];
            (*pos)++;
            i++;
        }
    }
    return logits;
}

/*
 * Handle a newly sampled piece while inside <calc>, <cas>, or <plot>.
 * Guards against nested opening tags before the closing tag arrives.
 * Returns 1 to continue generation, 0 if loop guard / stop sequence / abort fired.
 */
static int handle_in_tag_piece(Model *m, RunState *s, const Tokenizer *tok,
                               UIState *ui, int ai_idx, const char *piece,
                               TagState *tag_state, char *tail_buf,
                               size_t tail_cap, char *pending_tag,
                               size_t pending_cap, char *expr_buf,
                               size_t expr_buf_cap, size_t *expr_len,
                               int *pos, int steps, int *prev_token,
                               int *token, int *gen_count,
                               const NspireTimer *timer, int *aborted) {
    char clean_c[128];
    sanitize_piece_ascii(piece, clean_c, sizeof(clean_c));
    size_t plen = strlen(clean_c);
    size_t room = (expr_buf_cap - 1) - *expr_len;
    size_t copy_n = (plen < room) ? plen : room;
    memcpy(expr_buf + *expr_len, clean_c, copy_n);
    *expr_len += copy_n;
    expr_buf[*expr_len] = '\0';

    const char *close_lit = CALC_CLOSE_TAG;
    if (*tag_state == TAG_STATE_IN_CAS) close_lit = CAS_CLOSE_TAG;
    else if (*tag_state == TAG_STATE_IN_PLOT) close_lit = PLOT_CLOSE_TAG;

    char *close_tag = strstr(expr_buf, close_lit);
    TagState dummy_st = TAG_STATE_NORMAL;
    const char *dummy_tag = NULL;
    char *nested_open = find_earliest_open_tag(expr_buf, &dummy_st, &dummy_tag);
    if (nested_open != NULL && (close_tag == NULL || nested_open < close_tag)) {
        ui_msg_set_calc_pending(ui, ai_idx, 0);
        ui_msg_append_text(ui, ai_idx, " [loop stopped]");
        *tag_state = TAG_STATE_NORMAL;
        *expr_len = 0;
        expr_buf[0] = '\0';
        tail_buf[0] = '\0';
        pending_tag[0] = '\0';
        ui_render(ui);
        return 0;
    }

    if (close_tag != NULL) {
        *close_tag = '\0';
        TagState resolved_kind = *tag_state;
        float *inj_logits = resolve_and_inject_tag(
            m, s, tok, ui, ai_idx, resolved_kind, expr_buf, pos, steps,
            prev_token, token, aborted);
        *tag_state = TAG_STATE_NORMAL;
        *expr_len = 0;
        expr_buf[0] = '\0';
        tail_buf[0] = '\0';
        pending_tag[0] = '\0';

        if (*aborted || *pos >= steps || !inj_logits) {
            return 0;
        }
        int after_tag = argmax(inj_logits, m->cfg.vocab_size);
        if (is_stop_token(tok, after_tag)) {
            return 0;
        }
        const char *after_piece = decode_token(tok, *token, after_tag);
        if (is_stop_piece(after_piece)) {
            return 0;
        }
        (*gen_count)++;
        *prev_token = *token;
        *token = after_tag;
        update_live_tok_status(ui, timer, *gen_count, 0);
        return handle_normal_piece(ui, ai_idx, after_piece, tag_state, tail_buf,
                                   tail_cap, pending_tag, pending_cap,
                                   expr_buf, expr_buf_cap, expr_len);
    }

    if (*expr_len >= CALC_MAX_EXPR) {
        ui_msg_set_calc_pending(ui, ai_idx, 0);
        ui_msg_append_text(ui, ai_idx, " [calc limit] ");
        *tag_state = TAG_STATE_NORMAL;
        *expr_len = 0;
        expr_buf[0] = '\0';
        tail_buf[0] = '\0';
        pending_tag[0] = '\0';
    }
    ui_render(ui);
    return 1;
}

/* Process one newly predicted token ID and stream it cleanly to the UI/tag machine. */
static int emit_predicted_token(Model *m, RunState *s, const Tokenizer *tok,
                                UIState *ui, int ai_idx, int next,
                                TagState *tag_state, char *tail_buf,
                                size_t tail_cap, char *pending_tag,
                                size_t pending_cap, char *calc_expr_buf,
                                size_t calc_buf_cap, size_t *calc_len,
                                int steps, int *prev_tok, int *cur_tok,
                                int *gen_count, const NspireTimer *timer,
                                int *aborted) {
    if (is_stop_token(tok, next)) {
        return 0;
    }
    const char *piece = decode_token(tok, *cur_tok, next);
    if (is_stop_piece(piece)) {
        return 0;
    }
    (*gen_count)++;
    *prev_tok = *cur_tok;
    *cur_tok = next;
    update_live_tok_status(ui, timer, *gen_count, 0);

    if (*tag_state == TAG_STATE_NORMAL) {
        return handle_normal_piece(ui, ai_idx, piece, tag_state, tail_buf,
                                   tail_cap, pending_tag, pending_cap,
                                   calc_expr_buf, calc_buf_cap, calc_len);
    }
    return handle_in_tag_piece(m, s, tok, ui, ai_idx, piece, tag_state,
                               tail_buf, tail_cap, pending_tag, pending_cap,
                               calc_expr_buf, calc_buf_cap, calc_len,
                               &s->kv_pos, steps, prev_tok, cur_tok,
                               gen_count, timer, aborted);
}

/* =========================================================================
 * Sliding 2-Turn KV Anchor & Session Export (/documents/nspire-llm/nAI_notes.txt.tns)
 * ========================================================================= */

typedef struct {
    int  valid;
    int  tokens[ANCHOR_MAX_TOKENS];
    int  n_tokens;
    char user_text[160];
    char assistant_text[160];
} TurnAnchor;

static TurnAnchor g_turn_anchor;
static int        g_last_prompt_tokens = 0;

static void reset_turn_anchor(void) {
    memset(&g_turn_anchor, 0, sizeof(g_turn_anchor));
    g_last_math_expr[0] = '\0';
}

/* Flatten UIMsg text + inline calc/cas pills into clean plain ASCII. */
static void format_msg_plain_ascii(const UIMsg *m, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!m) return;

    char expanded[UI_MSG_MAX_TEXT * 2];
    size_t pos = 0;
    for (int i = 0; i < m->text_len && pos + 2 < sizeof(expanded); i++) {
        unsigned char c = (unsigned char)m->text[i];
        if (c >= UI_CALC_MARKER_BASE && c < UI_CALC_MARKER_BASE + UI_MAX_CALCS_PER_MSG) {
            int slot = (int)c - UI_CALC_MARKER_BASE;
            if (slot >= 0 && slot < m->n_calcs) {
                int w = snprintf(expanded + pos, sizeof(expanded) - pos, "%s",
                                 m->calcs[slot].result);
                if (w > 0) {
                    size_t add = (size_t)w;
                    if (pos + add >= sizeof(expanded)) add = sizeof(expanded) - pos - 1;
                    pos += add;
                }
            }
        } else if (c != UI_CALC_PENDING_MARKER) {
            expanded[pos++] = (char)c;
        }
    }
    expanded[pos] = '\0';
    ui_normalize_to_ascii(expanded, out, cap);
}

static void save_turn_anchor(const Tokenizer *tok, const char *user_ascii, const UIMsg *ai_msg) {
    if (!tok || !user_ascii || user_ascii[0] == '\0' || !ai_msg) return;

    char ans_ascii[320];
    format_msg_plain_ascii(ai_msg, ans_ascii, sizeof(ans_ascii));
    if (ans_ascii[0] == '\0' && ai_msg->plot.active) {
        snprintf(ans_ascii, sizeof(ans_ascii), "Plotted y = %s.", ai_msg->plot.expr);
    }
    if (ans_ascii[0] == '\0') return;

    char u_clean[160];
    ui_normalize_to_ascii(user_ascii, u_clean, sizeof(u_clean));
    snprintf(g_turn_anchor.user_text, sizeof(g_turn_anchor.user_text), "%.159s", u_clean);
    snprintf(g_turn_anchor.assistant_text, sizeof(g_turn_anchor.assistant_text), "%.159s", ans_ascii);

    char anchor_str[360];
    if (tok->is_chat_v12) {
        snprintf(anchor_str, sizeof(anchor_str), "<|user|>%.110s<|assistant|>%.140s",
                 g_turn_anchor.user_text, g_turn_anchor.assistant_text);
    } else {
        snprintf(anchor_str, sizeof(anchor_str), "Q: %.110s\nA: %.140s\n",
                 g_turn_anchor.user_text, g_turn_anchor.assistant_text);
    }

    int n = encode_text(tok, anchor_str, 0, tok->is_chat_v12 ? 0 : 1,
                        g_turn_anchor.tokens, ANCHOR_MAX_TOKENS);
    if (tok->is_chat_v12 && n < ANCHOR_MAX_TOKENS) {
        g_turn_anchor.tokens[n++] = EOS_ID;
    }
    g_turn_anchor.n_tokens = n;
    g_turn_anchor.valid = (n > 0) ? 1 : 0;
}

/* =========================================================================
 * TI-Nspire .tns Uncompressed PKZIP + Notes XML Exporter
 * ========================================================================= */

static uint32_t zip_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static int fwrite_exact(const void *buf, size_t len, FILE *f, size_t *bytes_written) {
    if (len == 0) return 1;
    size_t w = fwrite(buf, 1, len, f);
    if (w != len) return 0;
    *bytes_written += w;
    return 1;
}

static int write_zip_2files(const char *path,
                            const char *name1, const void *data1, size_t len1,
                            const char *name2, const void *data2, size_t len2) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;

    uint16_t nlen1 = (uint16_t)strlen(name1);
    uint16_t nlen2 = (uint16_t)strlen(name2);
    uint32_t crc1 = zip_crc32(data1, len1);
    uint32_t crc2 = zip_crc32(data2, len2);
    uint32_t off1 = 0;
    uint32_t off2 = 30u + (uint32_t)nlen1 + (uint32_t)len1;
    uint32_t cd_off = off2 + 30u + (uint32_t)nlen2 + (uint32_t)len2;
    uint32_t cd_size = (46u + (uint32_t)nlen1) + (46u + (uint32_t)nlen2);

    uint8_t hdr[46];
    size_t written = 0;
    int ok = 1;

    /* Entry 1 local header + payload */
    memset(hdr, 0, sizeof(hdr));
    put_u32_le(hdr + 0,  0x04034B50u);
    put_u16_le(hdr + 4,  20u);
    put_u16_le(hdr + 12, 0x5421u);
    put_u32_le(hdr + 14, crc1);
    put_u32_le(hdr + 18, (uint32_t)len1);
    put_u32_le(hdr + 22, (uint32_t)len1);
    put_u16_le(hdr + 26, nlen1);
    ok = ok && fwrite_exact(hdr, 30, f, &written)
            && fwrite_exact(name1, nlen1, f, &written)
            && fwrite_exact(data1, len1, f, &written);

    /* Entry 2 local header + payload */
    memset(hdr, 0, sizeof(hdr));
    put_u32_le(hdr + 0,  0x04034B50u);
    put_u16_le(hdr + 4,  20u);
    put_u16_le(hdr + 12, 0x5421u);
    put_u32_le(hdr + 14, crc2);
    put_u32_le(hdr + 18, (uint32_t)len2);
    put_u32_le(hdr + 22, (uint32_t)len2);
    put_u16_le(hdr + 26, nlen2);
    ok = ok && fwrite_exact(hdr, 30, f, &written)
            && fwrite_exact(name2, nlen2, f, &written)
            && fwrite_exact(data2, len2, f, &written);

    /* Central directory entries */
    memset(hdr, 0, sizeof(hdr));
    put_u32_le(hdr + 0,  0x02014B50u);
    put_u16_le(hdr + 4,  20u);
    put_u16_le(hdr + 6,  20u);
    put_u16_le(hdr + 14, 0x5421u);
    put_u32_le(hdr + 16, crc1);
    put_u32_le(hdr + 20, (uint32_t)len1);
    put_u32_le(hdr + 24, (uint32_t)len1);
    put_u16_le(hdr + 28, nlen1);
    put_u32_le(hdr + 42, off1);
    ok = ok && fwrite_exact(hdr, 46, f, &written)
            && fwrite_exact(name1, nlen1, f, &written);

    memset(hdr, 0, sizeof(hdr));
    put_u32_le(hdr + 0,  0x02014B50u);
    put_u16_le(hdr + 4,  20u);
    put_u16_le(hdr + 6,  20u);
    put_u16_le(hdr + 14, 0x5421u);
    put_u32_le(hdr + 16, crc2);
    put_u32_le(hdr + 20, (uint32_t)len2);
    put_u32_le(hdr + 24, (uint32_t)len2);
    put_u16_le(hdr + 28, nlen2);
    put_u32_le(hdr + 42, off2);
    ok = ok && fwrite_exact(hdr, 46, f, &written)
            && fwrite_exact(name2, nlen2, f, &written);

    /* End of central directory record */
    uint8_t eocd[22];
    memset(eocd, 0, sizeof(eocd));
    put_u32_le(eocd + 0,  0x06054B50u);
    put_u16_le(eocd + 8,  2u);
    put_u16_le(eocd + 10, 2u);
    put_u32_le(eocd + 12, cd_size);
    put_u32_le(eocd + 16, cd_off);
    ok = ok && fwrite_exact(eocd, 22, f, &written);

    if (fflush(f) != 0 || ferror(f) != 0) ok = 0;
    if (fclose(f) != 0) ok = 0;
    return (ok && written > 0) ? 1 : 0;
}

static int write_text_file(const char *path, const char *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    size_t written = 0;
    int ok = fwrite_exact(data, len, f, &written);
    if (fflush(f) != 0 || ferror(f) != 0) ok = 0;
    if (fclose(f) != 0) ok = 0;
    return (ok && written > 0) ? 1 : 0;
}

static void buf_append_raw(char *dst, size_t cap, size_t *pos, const char *s) {
    if (!s || *pos + 1 >= cap) return;
    size_t len = strlen(s);
    if (len > cap - 1 - *pos) len = cap - 1 - *pos;
    memcpy(dst + *pos, s, len);
    *pos += len;
    dst[*pos] = '\0';
}

static void xml_append_escaped(char *dst, size_t cap, size_t *pos, const char *s) {
    if (!s) return;
    for (size_t i = 0; s[i] != '\0' && *pos + 8 < cap; i++) {
        char c = s[i];
        if (c == '&')      buf_append_raw(dst, cap, pos, "&amp;");
        else if (c == '<') buf_append_raw(dst, cap, pos, "&lt;");
        else if (c == '>') buf_append_raw(dst, cap, pos, "&gt;");
        else if (c == '"') buf_append_raw(dst, cap, pos, "&quot;");
        else if (c == '\'')buf_append_raw(dst, cap, pos, "&apos;");
        else if ((unsigned char)c >= 0x20u || c == '\n') {
            dst[(*pos)++] = c;
            dst[*pos] = '\0';
        }
    }
}

static char g_export_txt[8192];
static char g_export_prob[14336];

static void build_export_payloads(const UIState *ui, size_t *out_txt_len,
                                  size_t *out_prob_len) {
    size_t tpos = 0;
    g_export_txt[0] = '\0';
    char hdr[160];
    snprintf(hdr, sizeof(hdr),
             "=== nAI v2.2 STEM Session Notes ===\nPack: %s | CAS: %s\n\n",
             ui->lang_badge[0] ? ui->lang_badge : "nAI", cas_backend_name());
    buf_append_raw(g_export_txt, sizeof(g_export_txt), &tpos, hdr);

    for (int i = 0; i < ui->msg_count; i++) {
        const UIMsg *m = &ui->msgs[i];
        char plain[UI_MSG_MAX_TEXT * 2];
        format_msg_plain_ascii(m, plain, sizeof(plain));
        char line[UI_MSG_MAX_TEXT * 2 + 32];
        snprintf(line, sizeof(line), "[%s] %s\n", m->is_ai ? "nAI" : "User", plain);
        buf_append_raw(g_export_txt, sizeof(g_export_txt), &tpos, line);

        for (int k = 0; k < m->n_calcs; k++) {
            char pe[UI_CALC_EXPR_CAP * 2], pr[UI_CALC_RES_CAP * 2];
            ui_normalize_to_ascii(m->calcs[k].expr, pe, sizeof(pe));
            ui_normalize_to_ascii(m->calcs[k].result, pr, sizeof(pr));
            snprintf(line, sizeof(line), "  [%s] %s = %s\n",
                     m->calcs[k].is_cas ? "CAS" : "CALC", pe, pr);
            buf_append_raw(g_export_txt, sizeof(g_export_txt), &tpos, line);
        }
        if (m->plot.active) {
            char px[96];
            ui_normalize_to_ascii(m->plot.expr, px, sizeof(px));
            snprintf(line, sizeof(line), "  [PLOT] y = %s, domain [%.6g, %.6g]\n",
                     px, m->plot.xmin, m->plot.xmax);
            buf_append_raw(g_export_txt, sizeof(g_export_txt), &tpos, line);
        }
        buf_append_raw(g_export_txt, sizeof(g_export_txt), &tpos, "\n");
    }

    size_t ppos = 0;
    g_export_prob[0] = '\0';
    buf_append_raw(g_export_prob, sizeof(g_export_prob), &ppos,
                   "<?xml version=\"1.0\" encoding=\"UTF-8\" ?>\n"
                   "<prob xmlns=\"urn:TI.Problem\" ver=\"1.0\">"
                   "<card><wdgt type=\"TI.Notepad\" ver=\"1.0\"><text>");
    xml_append_escaped(g_export_prob, sizeof(g_export_prob), &ppos, g_export_txt);
    buf_append_raw(g_export_prob, sizeof(g_export_prob), &ppos,
                   "</text></wdgt></card></prob>\n");

    *out_txt_len = tpos;
    *out_prob_len = ppos;
}

static int try_export_in_dir(const char *dir, size_t txt_len, size_t prob_len,
                             char *out_saved_path, size_t out_cap) {
    static const char DOC_XML[] =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" ?>\n"
        "<doc xmlns=\"urn:TI.Document\" ver=\"1.0\">"
        "<settings><autoApprox>0</autoApprox></settings></doc>\n";

    char zip_path[256], txt_path[256];
    const char *sep = (dir[0] != '\0' && dir[strlen(dir) - 1] == '/') ? "" : "/";
    snprintf(zip_path, sizeof(zip_path), "%s%s%s", dir, sep, EXPORT_DOC_NAME);
    snprintf(txt_path, sizeof(txt_path), "%s%s%s", dir, sep, EXPORT_TXT_NAME);

    int zip_ok = write_zip_2files(zip_path,
                                  "Document.xml", DOC_XML, sizeof(DOC_XML) - 1,
                                  "Problem1.xml", g_export_prob, prob_len);
    int txt_ok = write_text_file(txt_path, g_export_txt, txt_len);

    if (zip_ok) {
        if (out_saved_path && out_cap > 0) snprintf(out_saved_path, out_cap, "%s", zip_path);
        return 1;
    }
    if (txt_ok) {
        if (out_saved_path && out_cap > 0) snprintf(out_saved_path, out_cap, "%s", txt_path);
        return 1;
    }
    return 0;
}

static int export_chat_notes_to_dir(const UIState *ui, const char *dir,
                                    char *out_saved_path, size_t out_cap) {
    if (!ui) return 0;
    if (out_saved_path && out_cap > 0) out_saved_path[0] = '\0';

    size_t txt_len = 0, prob_len = 0;
    build_export_payloads(ui, &txt_len, &prob_len);
    if (txt_len == 0 || prob_len == 0) return 0;

    const char *primary = (dir && dir[0] != '\0') ? dir : g_app_dir;
    if (try_export_in_dir(primary, txt_len, prob_len, out_saved_path, out_cap)) {
        return 1;
    }
    if (strcmp(primary, "/documents") != 0 &&
        try_export_in_dir("/documents", txt_len, prob_len, out_saved_path, out_cap)) {
        return 1;
    }
    return 0;
}



/*
 * Execute one full prompt-to-answer inference turn with sliding 2-turn KV retention:
 *   1. Resets RunState.kv_pos = 0 and clears KV buffers cleanly.
 *   2. Prepends up to 64 anchor tokens from the immediately preceding turn (when
 *      available), leaving >= 192 tokens in the 256-token window for this turn.
 *   3. Runs 2-token batched prefill and exact-greedy STEM speculative decoding.
 */
static void run_generation(Model *m, RunState *s, const Tokenizer *tok,
                           UIState *ui, const char *display_user, const char *prompt) {
    reset_kv_cache(s, &m->cfg);
    g_last_spec_hits = 0;

    int prompt_tokens[MAX_SEQ_LEN];
    int num_prompt = 0;
    if (g_turn_anchor.valid && g_turn_anchor.n_tokens > 0) {
        prompt_tokens[num_prompt++] = BOS_ID;
        int copy_a = g_turn_anchor.n_tokens;
        if (copy_a > ANCHOR_MAX_TOKENS) copy_a = ANCHOR_MAX_TOKENS;
        for (int i = 0; i < copy_a && num_prompt < MAX_SEQ_LEN - 1; i++) {
            prompt_tokens[num_prompt++] = g_turn_anchor.tokens[i];
        }
        int cur_cap = (MAX_SEQ_LEN - 1) - num_prompt;
        if (cur_cap > 0) {
            num_prompt += encode_text(tok, prompt, 0, tok->is_chat_v12 ? 0 : 1,
                                      prompt_tokens + num_prompt, cur_cap);
        }
    } else {
        num_prompt = encode_text(tok, prompt, 1, tok->is_chat_v12 ? 0 : 1,
                                 prompt_tokens, MAX_SEQ_LEN - 1);
    }
    g_last_prompt_tokens = num_prompt;
    if (num_prompt <= 0) {
        return;
    }

    if (display_user && display_user[0] != '\0') {
        ui_add_msg(ui, 0, display_user);
    }
    int ai_idx = ui_add_msg(ui, 1, "");
    ui->generating = 1;
    ui_set_status(ui, "GEN.. [ESC]");
    ui_render(ui);

    int steps = m->cfg.seq_len;
    if (steps > MAX_SEQ_LEN) {
        steps = MAX_SEQ_LEN;
    }
    if (num_prompt > steps) {
        num_prompt = steps;
    }

    NspireTimer timer;
    nspire_timer_start(&timer);

    s->kv_pos = 0;
    int gen_count = 0;
    int aborted = 0;
    float *logits = NULL;

    TagState tag_state = TAG_STATE_NORMAL;
    char tail_buf[32] = {0};
    char pending_tag[16] = {0};
    char calc_expr_buf[CALC_MAX_EXPR + 16] = {0};
    size_t calc_len = 0;

    /* Phase 1: Prompt prefill (2 tokens per weight sweep via forward_batch2) */
    while (s->kv_pos < num_prompt) {
        if (ui_check_gen_keys(ui)) {
            aborted = 1;
            break;
        }
        if (!g_disable_speculative && s->kv_pos + 1 < num_prompt) {
            forward_batch2(m, s, prompt_tokens[s->kv_pos], prompt_tokens[s->kv_pos + 1], s->kv_pos);
            logits = s->logits2;
            s->kv_pos += 2;
        } else {
            logits = forward(m, s, prompt_tokens[s->kv_pos], s->kv_pos);
            s->kv_pos++;
        }
    }

    int prev_tok = (num_prompt >= 2) ? prompt_tokens[num_prompt - 2] : BOS_ID;
    int cur_tok  = prompt_tokens[num_prompt - 1];

    if (!aborted && s->kv_pos < steps && logits != NULL) {
        int first_pred = argmax(logits, m->cfg.vocab_size);
        if (!emit_predicted_token(m, s, tok, ui, ai_idx, first_pred,
                                  &tag_state, tail_buf, sizeof(tail_buf),
                                  pending_tag, sizeof(pending_tag),
                                  calc_expr_buf, sizeof(calc_expr_buf),
                                  &calc_len, steps, &prev_tok, &cur_tok,
                                  &gen_count, &timer, &aborted)) {
            aborted = aborted ? 1 : 0;
            goto done_gen;
        }
    }

    /* Phase 2: Exact-greedy decode with STEM suffix speculative verification */
    while (s->kv_pos < steps && !aborted) {
        if (ui_check_gen_keys(ui)) {
            aborted = 1;
            break;
        }
        int pos = s->kv_pos;
        int d1 = (!g_disable_speculative &&
                  tag_state == TAG_STATE_NORMAL &&
                  pending_tag[0] == '\0' &&
                  pos + 1 < steps)
                 ? stem_draft_lookup(prev_tok, cur_tok)
                 : 0;
        if (d1 > 0 && !is_stop_token(tok, d1)) {
            forward_batch2(m, s, cur_tok, d1, pos);
            s->kv_pos = pos + 1;
            int pred1 = argmax(s->logits, m->cfg.vocab_size);
            if (pred1 != d1) {
                if (!emit_predicted_token(m, s, tok, ui, ai_idx, pred1,
                                          &tag_state, tail_buf, sizeof(tail_buf),
                                          pending_tag, sizeof(pending_tag),
                                          calc_expr_buf, sizeof(calc_expr_buf),
                                          &calc_len, steps, &prev_tok, &cur_tok,
                                          &gen_count, &timer, &aborted)) {
                    break;
                }
            } else {
                int pred2 = argmax(s->logits2, m->cfg.vocab_size);
                if (!emit_predicted_token(m, s, tok, ui, ai_idx, d1,
                                          &tag_state, tail_buf, sizeof(tail_buf),
                                          pending_tag, sizeof(pending_tag),
                                          calc_expr_buf, sizeof(calc_expr_buf),
                                          &calc_len, steps, &prev_tok, &cur_tok,
                                          &gen_count, &timer, &aborted)) {
                    break;
                }
                /* Only commit the second KV slot if emitting d1 did not alter kv_pos. */
                if (s->kv_pos == pos + 1) {
                    s->kv_pos = pos + 2;
                    g_last_spec_hits++;
                    if (!emit_predicted_token(m, s, tok, ui, ai_idx, pred2,
                                              &tag_state, tail_buf, sizeof(tail_buf),
                                              pending_tag, sizeof(pending_tag),
                                              calc_expr_buf, sizeof(calc_expr_buf),
                                              &calc_len, steps, &prev_tok, &cur_tok,
                                              &gen_count, &timer, &aborted)) {
                        break;
                    }
                }
            }
        } else {
            float *lg = forward(m, s, cur_tok, pos);
            s->kv_pos = pos + 1;
            int pred = argmax(lg, m->cfg.vocab_size);
            if (!emit_predicted_token(m, s, tok, ui, ai_idx, pred,
                                      &tag_state, tail_buf, sizeof(tail_buf),
                                      pending_tag, sizeof(pending_tag),
                                      calc_expr_buf, sizeof(calc_expr_buf),
                                      &calc_len, steps, &prev_tok, &cur_tok,
                                      &gen_count, &timer, &aborted)) {
                break;
            }
        }
    }

done_gen:
    if (pending_tag[0] != '\0') {
        ui_msg_append_text(ui, ai_idx, pending_tag);
    }
    ui_msg_set_calc_pending(ui, ai_idx, 0);

    if (!aborted && display_user && display_user[0] != '\0' && ai_idx >= 0 && ai_idx < ui->msg_count) {
        save_turn_anchor(tok, display_user, &ui->msgs[ai_idx]);
    }

    ui->last_gen_tokens = gen_count;
    ui->last_gen_ms = nspire_timer_elapsed_ms(&timer);
    update_live_tok_status(ui, &timer, gen_count, aborted);
    nspire_timer_stop(&timer);

    ui->generating = 0;
    ui_render(ui);
}

/* Instant Direct C Calculator Mode (`= <expr>` or `/calc <expr>`): 0 ms, bypasses LLM. */
static void run_direct_calc(const Tokenizer *tok, UIState *ui, const char *display_user, const char *expr) {
    ui_add_msg(ui, 0, display_user);

    int err = 0;
    double res = eval_math_expr(expr, &err);
    char val_str[32];

    if (err == 2) {
        ui_add_msg(ui, 1, "calc error: division by zero");
        ui_set_status(ui, "CALC ERR");
        ui_render(ui);
        return;
    } else if (err != 0) {
        ui_add_msg(ui, 1, "calc error: invalid expression");
        ui_set_status(ui, "CALC ERR");
        ui_render(ui);
        return;
    }

    format_calc_result(res, val_str, sizeof(val_str));

    int ai_idx = ui_add_msg(ui, 1, "= ");
    ui_msg_add_calc(ui, ai_idx, expr, val_str);
    save_turn_anchor(tok, display_user, &ui->msgs[ai_idx]);
    ui_set_status(ui, "CALC 0ms");
    ui_render(ui);
}

/* Instant Direct CAS Mode (`= cas <expr>` or `cas <expr>`): evaluates symbolically & shows cyan pill. */
static void run_direct_cas(const Tokenizer *tok, UIState *ui, const char *display_user, const char *expr) {
    ui_add_msg(ui, 0, display_user);

    char res_buf[UI_CALC_RES_CAP];
    int ok = cas_eval(expr, res_buf, sizeof(res_buf));
    if (!ok) {
        char err_msg[128];
        snprintf(err_msg, sizeof(err_msg), "CAS error: %s", res_buf[0] ? res_buf : "unsupported");
        ui_add_msg(ui, 1, err_msg);
        ui_set_status(ui, "CAS ERR");
        ui_render(ui);
        return;
    }

    int ai_idx = ui_add_msg(ui, 1, "");
    ui_msg_add_cas(ui, ai_idx, expr, res_buf);
    record_last_math_expr(res_buf);
    save_turn_anchor(tok, display_user, &ui->msgs[ai_idx]);
    ui_set_status(ui, "CAS OK");
    ui_render(ui);
}

/* Instant Direct Plot Mode (`= plot <expr[, xmin, xmax]>` or `plot <expr>`): inline 150x76 curve. */
static void run_direct_plot(const Tokenizer *tok, UIState *ui, const char *display_user, const char *spec) {
    ui_add_msg(ui, 0, display_user);
    int ai_idx = ui_add_msg(ui, 1, "");
    if (!ui_msg_set_plot(ui, ai_idx, spec)) {
        ui_msg_append_text(ui, ai_idx, "Plot error: invalid expression or domain.");
        ui_set_status(ui, "PLOT ERR");
    } else {
        if (ai_idx >= 0 && ai_idx < ui->msg_count && ui->msgs[ai_idx].plot.active) {
            record_last_math_expr(ui->msgs[ai_idx].plot.expr);
        }
        save_turn_anchor(tok, display_user, &ui->msgs[ai_idx]);
        ui_set_status(ui, "PLOT OK");
    }
    ui_render(ui);
}

/*
 * Resolve conversational plot back-references against `g_last_math_expr`:
 *   - "its derivative" / "derivee" / "sa derivee" -> diff(g_last_math_expr, x)
 *   - "its integral" / "integrale"                 -> integrate(g_last_math_expr, x)
 *   - "it" / "that" / "the result" / "ca"          -> g_last_math_expr
 * Returns 1 if resolved cleanly to a plottable expression in `out_expr`.
 */
static int resolve_plot_followup(const char *plot_arg, char *out_expr, size_t cap) {
    if (!plot_arg || !out_expr || cap == 0 || g_last_math_expr[0] == '\0') {
        return 0;
    }
    char key[128];
    size_t j = 0;
    for (size_t i = 0; plot_arg[i] != '\0' && j + 1 < sizeof(key); i++) {
        char ch = (char)tolower((unsigned char)plot_arg[i]);
        if (ch == '?' || ch == '!' || ch == '.') continue;
        key[j++] = ch;
    }
    while (j > 0 && isspace((unsigned char)key[j - 1])) j--;
    key[j] = '\0';
    if (key[0] == '\0') return 0;

    if (strstr(key, "derivative") != NULL || strstr(key, "derivee") != NULL) {
        char cmd[224], cas_res[UI_CALC_RES_CAP];
        snprintf(cmd, sizeof(cmd), "diff(%s, x)", g_last_math_expr);
        if (cas_eval(cmd, cas_res, sizeof(cas_res)) && ui_can_plot(cas_res)) {
            snprintf(out_expr, cap, "%s", cas_res);
            return 1;
        }
        return 0;
    }
    if (strstr(key, "integral") != NULL || strstr(key, "integrale") != NULL ||
        strstr(key, "primitive") != NULL) {
        char cmd[224], cas_res[UI_CALC_RES_CAP];
        snprintf(cmd, sizeof(cmd), "integrate(%s, x)", g_last_math_expr);
        if (cas_eval(cmd, cas_res, sizeof(cas_res)) && ui_can_plot(cas_res)) {
            snprintf(out_expr, cap, "%s", cas_res);
            return 1;
        }
        return 0;
    }
    if (strcmp(key, "it") == 0 || strcmp(key, "that") == 0 ||
        strcmp(key, "this") == 0 || strcmp(key, "the result") == 0 ||
        strcmp(key, "result") == 0 || strcmp(key, "ca") == 0 ||
        strcmp(key, "le resultat") == 0 || strcmp(key, "la fonction") == 0) {
        if (ui_can_plot(g_last_math_expr)) {
            snprintf(out_expr, cap, "%.95s", g_last_math_expr);
            return 1;
        }
    }
    return 0;
}

static int starts_with_kw_ci(const char *s, const char *kw) {
    size_t klen = strlen(kw);
    for (size_t i = 0; i < klen; i++) {
        if (s[i] == '\0' || tolower((unsigned char)s[i]) != tolower((unsigned char)kw[i])) {
            return 0;
        }
    }
    return s[klen] == '\0' || isspace((unsigned char)s[klen]);
}

static void format_idle_status(const Model *m, char *buf, size_t cap) {
    uint64_t bytes = (uint64_t)expected_model_bytes(&m->cfg);
    uint64_t mib_x10 = (bytes * 10ULL + 524288ULL) / 1048576ULL;
    const char *mode_tag = (m->load_mode == LOAD_MODE_STREAMING) ? "STR" : "RAM";
    snprintf(buf, cap, "%s %lu.%luM", mode_tag,
             (unsigned long)(mib_x10 / 10ULL),
             (unsigned long)(mib_x10 % 10ULL));
}

/* =========================================================================
 * Interactive Entry Point
 * ========================================================================= */

static UIState g_ui;

static char *trim_whitespace(char *s) {
    while (*s != '\0' && isspace((unsigned char)*s)) {
        s++;
    }
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        s[--len] = '\0';
    }
    return s;
}

typedef enum {
    LANG_EN = 0,
    LANG_FR = 1,
    LANG_LEGACY = 2
} LangPack;

static int file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        return 0;
    }
    fclose(f);
    return 1;
}

static void get_lang_paths(LangPack lang, const char **model_path, const char **tok_path) {
    if (lang == LANG_EN) {
        *model_path = file_exists(EN_MODEL_Q4_PATH) ? EN_MODEL_Q4_PATH : EN_MODEL_Q8_PATH;
        *tok_path = EN_TOKENIZER_PATH;
    } else if (lang == LANG_FR) {
        *model_path = file_exists(FR_MODEL_Q4_PATH) ? FR_MODEL_Q4_PATH : FR_MODEL_Q8_PATH;
        *tok_path = FR_TOKENIZER_PATH;
    } else {
        *model_path = file_exists(LEGACY_MODEL_Q4_PATH) ? LEGACY_MODEL_Q4_PATH : LEGACY_MODEL_Q8_PATH;
        *tok_path = LEGACY_TOKENIZER_PATH;
    }
}

static const char *lang_code(LangPack lang) {
    if (lang == LANG_EN) return "EN";
    if (lang == LANG_FR) return "FR";
    return "ROOT";
}

static void format_lang_badge(LangPack lang, const Model *m, char *buf, size_t cap) {
    const char *tier = (m && m->is_q4) ? "37M" : "18.4M";
    if (lang == LANG_EN) {
        snprintf(buf, cap, "EN %s", tier);
    } else if (lang == LANG_FR) {
        snprintf(buf, cap, "FR %s", tier);
    } else {
        snprintf(buf, cap, "%s", tier);
    }
}

static const char *lang_demo_prompt(LangPack lang) {
    if (lang == LANG_EN) return DEMO_PROMPT_EN;
    if (lang == LANG_FR) return DEMO_PROMPT_FR;
    return DEMO_PROMPT_LEGACY;
}

static int lang_pack_available(LangPack lang) {
    const char *mpath = NULL;
    const char *tpath = NULL;
    get_lang_paths(lang, &mpath, &tpath);
    return file_exists(mpath) && file_exists(tpath);
}

static int load_language_pack(LangPack lang, Model *m, RunState *s,
                              Tokenizer *tok, UIState *ui) {
    const char *mpath = NULL;
    const char *tpath = NULL;
    get_lang_paths(lang, &mpath, &tpath);

    char l1[64], l2[64];
    snprintf(l1, sizeof(l1), "Loading [%s] model...", lang_code(lang));
    snprintf(l2, sizeof(l2), "Arch: %s %s", BUILD_TARGET_TAG, BUILD_KERNEL_TAG);
    ui_draw_splash(ui, "v2.2 RGB565", l1, l2, "Reading Q4_0/Q8_0 weights...");

    if (!load_model(mpath, m)) {
        ui_draw_splash(ui, "ERROR", "Failed to load model binary", mpath, "Press any key to exit");
        return 0;
    }

    snprintf(l1, sizeof(l1), "dim=%ld L=%ld H=%ld V=%ld (%s)",
             (long)m->cfg.dim, (long)m->cfg.n_layers,
             (long)m->cfg.n_heads, (long)m->cfg.vocab_size,
             m->is_q4 ? "Q4_0" : "Q8_0");
    snprintf(l2, sizeof(l2), "Mode: %s", load_mode_name(m->load_mode));
    ui_draw_splash(ui, "v2.2 RGB565", l1, l2, "Loading BPE tokenizer...");

    if (!load_tokenizer(tpath, tok, m->cfg.vocab_size)) {
        ui_draw_splash(ui, "ERROR", "Failed to load tokenizer.bin.tns", tpath, "Press any key to exit");
        free_model(m);
        return 0;
    }

    if (!alloc_run_state(s, &m->cfg)) {
        ui_draw_splash(ui, "ERROR", "Out of memory for RunState!", "", "Press any key to exit");
        free_tokenizer(tok);
        free_model(m);
        return 0;
    }

    char badge[16];
    format_lang_badge(lang, m, badge, sizeof(badge));
    ui_set_lang(ui, badge, lang == LANG_FR);
    return 1;
}

static int detect_startup_language(LangPack *out_lang) {
    if (lang_pack_available(LANG_EN)) {
        *out_lang = LANG_EN;
        return 1;
    }
    if (lang_pack_available(LANG_FR)) {
        *out_lang = LANG_FR;
        return 1;
    }
    if (lang_pack_available(LANG_LEGACY)) {
        *out_lang = LANG_LEGACY;
        return 1;
    }
    return 0;
}

static void format_stem_prompt(LangPack lang, const Tokenizer *tok,
                               const char *input, char *out, size_t cap) {
    if (tok->is_chat_v12) {
        snprintf(out, cap, "<|user|>%s<|assistant|>", input);
        return;
    }
    if (lang == LANG_LEGACY) {
        snprintf(out, cap, "%s", input);
        return;
    }
    if ((input[0] == 'Q' || input[0] == 'q') && input[1] == ':') {
        snprintf(out, cap, "Q:%s\nA:", input + 2);
    } else {
        snprintf(out, cap, "Q: %s\nA:", input);
    }
}

static void add_welcome_msg(UIState *ui, const Model *m, const Tokenizer *tok, LangPack lang) {
    char msg[240];
    snprintf(msg, sizeof(msg),
             "Loaded %s (%s, dim=%ld L=%ld %s, %s). Keys: MENU=STEM, VAR=calc, TAB=EN/FR, DOC=clear, Up/Dn=scroll.",
             lang_code(lang), m->is_q4 ? "Q4_0" : "Q8_0",
             (long)m->cfg.dim, (long)m->cfg.n_layers,
             load_mode_name(m->load_mode),
             tok->is_chat_v12 ? (m->is_q4 ? "v2.2" : "v1.2") : "legacy");
    ui_add_msg(ui, 1, msg);
}

static void handle_switch_lang(LangPack *active_lang, LangPack target,
                               Model *model, RunState *state, Tokenizer *tok, UIState *ui) {
    if (target == *active_lang) {
        return;
    }
    if (!lang_pack_available(target)) {
        ui_set_status(ui, (target == LANG_EN) ? "NO en/ PACK" : "NO fr/ PACK");
        ui_render(ui);
        return;
    }
    free_run_state(state);
    free_tokenizer(tok);
    free_model(model);

    if (load_language_pack(target, model, state, tok, ui)) {
        *active_lang = target;
        reset_kv_cache(state, &model->cfg);
        reset_turn_anchor();
        ui_add_msg(ui, 1, (target == LANG_FR) ? "Mode Francais actif." : "English mode active.");
        char idle_st[32];
        format_idle_status(model, idle_st, sizeof(idle_st));
        ui_set_status(ui, idle_st);
        ui_render(ui);
    } else if (!load_language_pack(*active_lang, model, state, tok, ui)) {
        ui_draw_splash(ui, "FATAL", "Could not restore model pack", "", "Press any key to exit");
        ui_wait_any_key();
        exit(1);
    }
}

static void perform_export_notes(UIState *ui) {
    char saved_path[256];
    if (export_chat_notes_to_dir(ui, g_app_dir, saved_path, sizeof(saved_path))) {
        char toast[128];
        snprintf(toast, sizeof(toast), "Saved to %.110s", saved_path);
        ui_show_toast(ui, toast);
        ui_set_status(ui, "EXPORTED");
    } else {
        ui_show_toast(ui, "Export error: cannot write file");
        ui_set_status(ui, "EXPORT ERR");
    }
    ui_render(ui);
}

#ifndef NSPIRE_HOST_TEST
int main(int argc, char **argv) {
    Model model;
    RunState state;
    Tokenizer tok;
    LangPack active_lang = LANG_EN;

    init_app_dir((argc > 0 && argv) ? argv[0] : NULL);

    memset(&model, 0, sizeof(model));
    memset(&state, 0, sizeof(state));
    memset(&tok, 0, sizeof(tok));

    if (!ui_init(&g_ui)) {
        return 1;
    }

    if (!detect_startup_language(&active_lang)) {
        ui_draw_splash(&g_ui, "v2.2 ERROR",
                       "No model pack found under",
                       "/documents/nspire-llm/ (or en/, fr/)",
                       "Press any key to exit");
        ui_wait_any_key();
        ui_shutdown(&g_ui);
        return 1;
    }

    if (!load_language_pack(active_lang, &model, &state, &tok, &g_ui)) {
        ui_wait_any_key();
        ui_shutdown(&g_ui);
        return 1;
    }

    reset_turn_anchor();
    add_welcome_msg(&g_ui, &model, &tok, active_lang);
    char idle_st[32];
    format_idle_status(&model, idle_st, sizeof(idle_st));
    ui_set_status(&g_ui, idle_st);
    ui_render(&g_ui);

    char prompt_buf[UI_INPUT_CAP];
    char formatted_prompt[224];
    for (;;) {
        UIAction act = ui_poll_input(&g_ui, prompt_buf, sizeof(prompt_buf));
        if (act == UI_ACT_NONE) {
            continue;
        }
        if (act == UI_ACT_QUIT) {
            break;
        }
        if (act == UI_ACT_EXPORT) {
            perform_export_notes(&g_ui);
            continue;
        }
        if (act == UI_ACT_CLEAR) {
            reset_kv_cache(&state, &model.cfg);
            reset_turn_anchor();
            ui_clear_msgs(&g_ui);
            add_welcome_msg(&g_ui, &model, &tok, active_lang);
            ui_render(&g_ui);
            continue;
        }
        if (act == UI_ACT_SWITCH_LANG) {
            LangPack target = (active_lang == LANG_FR) ? LANG_EN : LANG_FR;
            handle_switch_lang(&active_lang, target, &model, &state, &tok, &g_ui);
            continue;
        }
        if (act == UI_ACT_DEMO) {
            const char *demo_user = (active_lang == LANG_FR)
                ? "U = ? si R = 100 ohm, I = 1 A"
                : "R = 100 ohms, I = 1 amp, V = ?";
            const char *demo_p = tok.is_chat_v12
                ? (active_lang == LANG_FR
                       ? "<|user|>R = ? si U = 9 V, I = 30 mA<|assistant|>"
                       : DEMO_PROMPT_V12)
                : lang_demo_prompt(active_lang);
            if (tok.is_chat_v12 && active_lang == LANG_FR) {
                demo_user = "R = ? si U = 9 V, I = 30 mA";
            }
            run_generation(&model, &state, &tok, &g_ui, demo_user, demo_p);
            continue;
        }

        char *cmd = trim_whitespace(prompt_buf);
        if (cmd[0] == '\0') {
            continue;
        }
        char ascii_buf[256];
        ui_normalize_to_ascii(cmd, ascii_buf, sizeof(ascii_buf));
        char *ascii_cmd = trim_whitespace(ascii_buf);
        if (ascii_cmd[0] == '\0') {
            continue;
        }

        if (strcmp(ascii_cmd, "/quit") == 0 || strcmp(ascii_cmd, "/exit") == 0) {
            break;
        } else if (strcmp(ascii_cmd, "/export") == 0) {
            perform_export_notes(&g_ui);
        } else if (strcmp(ascii_cmd, "/clear") == 0) {
            reset_kv_cache(&state, &model.cfg);
            reset_turn_anchor();
            ui_clear_msgs(&g_ui);
            add_welcome_msg(&g_ui, &model, &tok, active_lang);
            ui_render(&g_ui);
        } else if (strncmp(ascii_cmd, "/lang", 5) == 0 &&
                   (ascii_cmd[5] == '\0' || isspace((unsigned char)ascii_cmd[5]))) {
            char *arg = trim_whitespace(ascii_cmd + 5);
            if (strcmp(arg, "en") == 0 || strcmp(arg, "EN") == 0) {
                handle_switch_lang(&active_lang, LANG_EN, &model, &state, &tok, &g_ui);
            } else if (strcmp(arg, "fr") == 0 || strcmp(arg, "FR") == 0) {
                handle_switch_lang(&active_lang, LANG_FR, &model, &state, &tok, &g_ui);
            } else {
                ui_add_msg(&g_ui, 1, "Usage: /lang <en|fr>");
                ui_render(&g_ui);
            }
        } else if (strcmp(ascii_cmd, "/demo") == 0) {
            const char *demo_p = tok.is_chat_v12 ? DEMO_PROMPT_V12 : lang_demo_prompt(active_lang);
            run_generation(&model, &state, &tok, &g_ui, "Demo STEM", demo_p);
        } else if (ascii_cmd[0] == '=') {
            char *expr = trim_whitespace(ascii_cmd + 1);
            if (expr[0] == '\0') {
                ui_add_msg(&g_ui, 1, "Usage: = <expr> | = cas <expr> | = plot <expr>");
                ui_render(&g_ui);
            } else if (starts_with_kw_ci(expr, "cas")) {
                char *cas_e = trim_whitespace(expr + 3);
                if (cas_e[0] == '\0') {
                    ui_add_msg(&g_ui, 1, "Usage: = cas <expr>");
                    ui_render(&g_ui);
                } else {
                    run_direct_cas(&tok, &g_ui, cmd, cas_e);
                }
            } else if (starts_with_kw_ci(expr, "plot")) {
                char *plot_e = trim_whitespace(expr + 4);
                char resolved[160];
                if (plot_e[0] == '\0') {
                    ui_add_msg(&g_ui, 1, "Usage: = plot <expr[, xmin, xmax]>");
                    ui_render(&g_ui);
                } else if (resolve_plot_followup(plot_e, resolved, sizeof(resolved))) {
                    run_direct_plot(&tok, &g_ui, cmd, resolved);
                } else {
                    run_direct_plot(&tok, &g_ui, cmd, plot_e);
                }
            } else {
                run_direct_calc(&tok, &g_ui, cmd, expr);
            }
        } else if (starts_with_kw_ci(ascii_cmd, "cas") || starts_with_kw_ci(ascii_cmd, "/cas")) {
            size_t off = (ascii_cmd[0] == '/') ? 4u : 3u;
            char *cas_e = trim_whitespace(ascii_cmd + off);
            if (cas_e[0] == '\0') {
                ui_add_msg(&g_ui, 1, "Usage: cas <expr>");
                ui_render(&g_ui);
            } else {
                run_direct_cas(&tok, &g_ui, cmd, cas_e);
            }
        } else if (starts_with_kw_ci(ascii_cmd, "plot") || starts_with_kw_ci(ascii_cmd, "/plot")) {
            size_t off = (ascii_cmd[0] == '/') ? 5u : 4u;
            char *plot_e = trim_whitespace(ascii_cmd + off);
            char resolved[160];
            if (plot_e[0] == '\0') {
                ui_add_msg(&g_ui, 1, "Usage: plot <expr[, xmin, xmax]>");
                ui_render(&g_ui);
            } else if (resolve_plot_followup(plot_e, resolved, sizeof(resolved))) {
                run_direct_plot(&tok, &g_ui, cmd, resolved);
            } else if (ui_can_plot(plot_e)) {
                run_direct_plot(&tok, &g_ui, cmd, plot_e);
            } else if (ascii_cmd[0] == '/') {
                run_direct_plot(&tok, &g_ui, cmd, plot_e);
            } else {
                format_stem_prompt(active_lang, &tok, ascii_cmd, formatted_prompt, sizeof(formatted_prompt));
                run_generation(&model, &state, &tok, &g_ui, cmd, formatted_prompt);
            }
        } else if (strncmp(ascii_cmd, "/calc", 5) == 0 &&
                   (ascii_cmd[5] == '\0' || isspace((unsigned char)ascii_cmd[5]))) {
            char *expr = trim_whitespace(ascii_cmd + 5);
            if (expr[0] == '\0') {
                ui_add_msg(&g_ui, 1, "Usage: /calc <expression>");
                ui_render(&g_ui);
            } else {
                run_direct_calc(&tok, &g_ui, cmd, expr);
            }
        } else {
            format_stem_prompt(active_lang, &tok, ascii_cmd, formatted_prompt, sizeof(formatted_prompt));
            run_generation(&model, &state, &tok, &g_ui, cmd, formatted_prompt);
        }
    }

    free_run_state(&state);
    free_tokenizer(&tok);
    free_model(&model);
    ui_shutdown(&g_ui);
    return 0;
}
#endif /* NSPIRE_HOST_TEST */
