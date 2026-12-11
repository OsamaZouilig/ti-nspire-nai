/*
 * nspire-llm: Minimal Quantized (Q8_0) Transformer Inference Engine for TI-Nspire
 *
 * Step 4: Interactive Keypad Prompting, Clean Byte-Token Decoding, and
 *         Native C <calc>...</calc> Tool-Calling & Arithmetic Evaluator Hook.
 *
 * Designed for TI-Nspire CX CAS (24 MB contiguous malloc limit, 132 MHz ARM926EJ-S)
 * and TI-Nspire CX II CAS (396 MHz ARM926EJ-S).
 *
 * Key design choices:
 *   1. Per-layer malloc(): each Q8 weight matrix is allocated separately so the
 *      ~16 MB model never requires a single giant contiguous heap block.
 *   2. Zero-float matmul(): Q8_0 weights (int8_t, block=32) and dynamic Q8_0
 *      activations (int8_t, block=32) with Q16.16 int32_t scales are multiplied
 *      using pure integer ARMv5TE SMLABB/MLA accumulation. Only a single float
 *      conversion happens once per output row outside the inner loops.
 *   3. Capped seq_len=256 & INT8 KV cache: keeps KV cache under ~1 MB.
 *   4. Zero-leak multi-turn loop: all buffers are allocated once at startup.
 */

#include <os.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <nspireio/nspireio.h>

#define EN_MODEL_PATH      "/documents/nspire-llm/en/model_q8.bin.tns"
#define EN_TOKENIZER_PATH  "/documents/nspire-llm/en/tokenizer.bin.tns"
#define FR_MODEL_PATH      "/documents/nspire-llm/fr/model_q8.bin.tns"
#define FR_TOKENIZER_PATH  "/documents/nspire-llm/fr/tokenizer.bin.tns"
#define LEGACY_MODEL_PATH      "/documents/nspire-llm/model_q8.bin.tns"
#define LEGACY_TOKENIZER_PATH  "/documents/nspire-llm/tokenizer.bin.tns"

#define Q8_MAGIC        0x3851534E /* "NSQ8" */
#define Q8_VERSION      1
#define Q8_GROUP_SIZE   32

#define MAX_SEQ_LEN     256
#define MAX_GEN_TOKENS  128
#define DEMO_PROMPT_EN \
    "Q: A 12V source feeds a 470 ohm and 1000 ohm resistor in series. Find the current.\nA:"
#define DEMO_PROMPT_FR \
    "Q: Une source de 12V alimente deux resistances de 470 ohm et 1000 ohm en serie. Calcule le courant.\nA:"
#define DEMO_PROMPT_LEGACY "Once upon a time"
#define DEMO_PROMPT_V12 "<|user|>R = 100 ohms, I = 1 amp, V = ?<|assistant|>"

#define CALC_MAX_EXPR   64
#define CALC_OPEN_TAG   "<calc>"
#define CALC_CLOSE_TAG  "</calc>"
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
#define TIMER1_LOAD     (*(volatile uint32_t *)0x900D0000)
#define TIMER1_VALUE    (*(volatile uint32_t *)0x900D0004)
#define TIMER1_CTRL     (*(volatile uint32_t *)0x900D0008)
#define TIMER1_HZ       32768ULL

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
    int8_t  *q;        /* [n_elems] symmetric INT8 weights */
    int32_t *s;        /* [n_elems / 32] Q16.16 block max-abs scale */
    size_t   n_elems;
} Q8Tensor;

typedef struct {
    int8_t  *q;        /* [n_elems] dynamic INT8 activations */
    int32_t *s;        /* [n_elems / 32] Q16.16 block max-abs scale */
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
    LoadMode      load_mode;
    uint8_t      *blob;          /* contiguous whole-model RAM buffer if preloaded */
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
    int8_t *key_cache;   /* [n_layers * seq_len * kv_dim] INT8 K cache */
    float  *key_scales;  /* [n_layers * seq_len] per-token K dequant scale */
    int8_t *value_cache; /* [n_layers * seq_len * kv_dim] INT8 V cache */
    float  *value_scales;/* [n_layers * seq_len] per-token V dequant scale */
    float  *rope_cos;    /* [seq_len * (head_size / 2)] precomputed cos */
    float  *rope_sin;    /* [seq_len * (head_size / 2)] precomputed sin */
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
 * Memory & File Loading Helpers
 * ========================================================================= */

static int read_exact(FILE *f, void *dst, size_t bytes) {
    return fread(dst, 1, bytes, f) == bytes;
}

static int alloc_q8_tensor(Q8Tensor *t, size_t n_elems) {
    size_t n_blocks = n_elems / Q8_GROUP_SIZE;
    t->n_elems = n_elems;
    t->q = (int8_t *)malloc(n_elems);
    t->s = (int32_t *)malloc(n_blocks * sizeof(int32_t));
    if (!t->q || !t->s) {
        free(t->q);
        free(t->s);
        t->q = NULL;
        t->s = NULL;
        t->n_elems = 0;
        return 0;
    }
    return 1;
}

static int read_q8_into(FILE *f, Q8Tensor *t) {
    size_t n_blocks = t->n_elems / Q8_GROUP_SIZE;
    return read_exact(f, t->q, t->n_elems) &&
           read_exact(f, t->s, n_blocks * sizeof(int32_t));
}

static int read_q8_tensor(FILE *f, Q8Tensor *t, size_t n_elems) {
    if (!alloc_q8_tensor(t, n_elems)) {
        return 0;
    }
    return read_q8_into(f, t);
}

static void free_q8_tensor(Q8Tensor *t) {
    free(t->q);
    free(t->s);
    t->q = NULL;
    t->s = NULL;
    t->n_elems = 0;
}

static void free_layer_weights(LayerWeights *lw) {
    free(lw->rms_att);
    free(lw->rms_ffn);
    lw->rms_att = NULL;
    lw->rms_ffn = NULL;
    free_q8_tensor(&lw->wq);
    free_q8_tensor(&lw->wk);
    free_q8_tensor(&lw->wv);
    free_q8_tensor(&lw->wo);
    free_q8_tensor(&lw->w1);
    free_q8_tensor(&lw->w2);
    free_q8_tensor(&lw->w3);
}

static int alloc_layer_weights(LayerWeights *lw, int dim, int hidden_dim, int kv_dim) {
    memset(lw, 0, sizeof(*lw));
    lw->rms_att = (float *)malloc((size_t)dim * sizeof(float));
    lw->rms_ffn = (float *)malloc((size_t)dim * sizeof(float));
    if (!lw->rms_att || !lw->rms_ffn ||
        !alloc_q8_tensor(&lw->wq, (size_t)dim * (size_t)dim) ||
        !alloc_q8_tensor(&lw->wk, (size_t)kv_dim * (size_t)dim) ||
        !alloc_q8_tensor(&lw->wv, (size_t)kv_dim * (size_t)dim) ||
        !alloc_q8_tensor(&lw->wo, (size_t)dim * (size_t)dim) ||
        !alloc_q8_tensor(&lw->w1, (size_t)hidden_dim * (size_t)dim) ||
        !alloc_q8_tensor(&lw->w2, (size_t)dim * (size_t)hidden_dim) ||
        !alloc_q8_tensor(&lw->w3, (size_t)hidden_dim * (size_t)dim)) {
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
           read_q8_into(f, &lw->wq) &&
           read_q8_into(f, &lw->wk) &&
           read_q8_into(f, &lw->wv) &&
           read_q8_into(f, &lw->wo) &&
           read_q8_into(f, &lw->w1) &&
           read_q8_into(f, &lw->w2) &&
           read_q8_into(f, &lw->w3);
}

static size_t q8_tensor_bytes(size_t n_elems) {
    return n_elems + (n_elems / Q8_GROUP_SIZE) * sizeof(int32_t);
}

static size_t layer_disk_bytes(int dim, int hidden_dim, int kv_dim) {
    return 2u * (size_t)dim * sizeof(float) +
           q8_tensor_bytes((size_t)dim * (size_t)dim) +
           q8_tensor_bytes((size_t)kv_dim * (size_t)dim) +
           q8_tensor_bytes((size_t)kv_dim * (size_t)dim) +
           q8_tensor_bytes((size_t)dim * (size_t)dim) +
           q8_tensor_bytes((size_t)hidden_dim * (size_t)dim) +
           q8_tensor_bytes((size_t)dim * (size_t)hidden_dim) +
           q8_tensor_bytes((size_t)hidden_dim * (size_t)dim);
}

static size_t expected_model_bytes(const Q8Header *cfg) {
    int dim = cfg->dim;
    int hidden_dim = cfg->hidden_dim;
    int kv_dim = (dim * cfg->n_kv_heads) / cfg->n_heads;
    size_t total = sizeof(Q8Header);
    total += q8_tensor_bytes((size_t)cfg->vocab_size * (size_t)dim);
    total += (size_t)cfg->n_layers * layer_disk_bytes(dim, hidden_dim, kv_dim);
    total += (size_t)dim * sizeof(float);
    if (!cfg->shared_weights) {
        total += q8_tensor_bytes((size_t)cfg->vocab_size * (size_t)dim);
    }
    return total;
}

static void bind_q8_from_blob(uint8_t **ptr, Q8Tensor *t, size_t n_elems) {
    size_t n_blocks = n_elems / Q8_GROUP_SIZE;
    t->n_elems = n_elems;
    t->q = (int8_t *)(*ptr);
    *ptr += n_elems;
    t->s = (int32_t *)(*ptr);
    *ptr += n_blocks * sizeof(int32_t);
}

static float *bind_f32_from_blob(uint8_t **ptr, size_t n_elems) {
    float *p = (float *)(*ptr);
    *ptr += n_elems * sizeof(float);
    return p;
}

static void free_model(Model *m) {
    if (m->load_mode == LOAD_MODE_CONTIGUOUS) {
        free(m->layers);
        free(m->blob);
    } else {
        free_q8_tensor(&m->token_emb);
        if (m->layers) {
            int n_alloc = (m->load_mode == LOAD_MODE_STREAMING) ? 1 : m->cfg.n_layers;
            for (int l = 0; l < n_alloc; l++) {
                free_layer_weights(&m->layers[l]);
            }
            free(m->layers);
        }
        free(m->rms_final);
        if (!m->cfg.shared_weights) {
            free_q8_tensor(&m->wcls_own);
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
    if (hdr.magic != Q8_MAGIC || hdr.version != Q8_VERSION ||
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
     * 1. Fast path: single contiguous RAM preload (eliminates all per-token
     *    flash fread/fseek overhead on 22-24 MB CX / CX II heaps).
     */
    uint8_t *blob = (uint8_t *)malloc(total_bytes);
    if (blob != NULL && (((uintptr_t)blob & 3u) == 0u)) {
        LayerWeights *layers = (LayerWeights *)calloc((size_t)n_layers, sizeof(LayerWeights));
        if (layers != NULL && fseek(f, 0, SEEK_SET) == 0 &&
            read_exact(f, blob, total_bytes)) {
            fclose(f);
            m->cfg = hdr;
            m->load_mode = LOAD_MODE_CONTIGUOUS;
            m->blob = blob;
            m->layers = layers;
            m->loaded_layer = -1;

            uint8_t *ptr = blob + sizeof(Q8Header);
            bind_q8_from_blob(&ptr, &m->token_emb, (size_t)hdr.vocab_size * (size_t)dim);
            for (int l = 0; l < n_layers; l++) {
                LayerWeights *lw = &m->layers[l];
                lw->rms_att = bind_f32_from_blob(&ptr, (size_t)dim);
                lw->rms_ffn = bind_f32_from_blob(&ptr, (size_t)dim);
                bind_q8_from_blob(&ptr, &lw->wq, (size_t)dim * (size_t)dim);
                bind_q8_from_blob(&ptr, &lw->wk, (size_t)kv_dim * (size_t)dim);
                bind_q8_from_blob(&ptr, &lw->wv, (size_t)kv_dim * (size_t)dim);
                bind_q8_from_blob(&ptr, &lw->wo, (size_t)dim * (size_t)dim);
                bind_q8_from_blob(&ptr, &lw->w1, (size_t)hidden_dim * (size_t)dim);
                bind_q8_from_blob(&ptr, &lw->w2, (size_t)dim * (size_t)hidden_dim);
                bind_q8_from_blob(&ptr, &lw->w3, (size_t)hidden_dim * (size_t)dim);
            }
            m->rms_final = bind_f32_from_blob(&ptr, (size_t)dim);
            if (hdr.shared_weights) {
                m->wcls = &m->token_emb;
            } else {
                bind_q8_from_blob(&ptr, &m->wcls_own, (size_t)hdr.vocab_size * (size_t)dim);
                m->wcls = &m->wcls_own;
            }
            if (m->cfg.seq_len > MAX_SEQ_LEN) {
                m->cfg.seq_len = MAX_SEQ_LEN;
            }
            return 1;
        }
        free(layers);
    }
    free(blob);

    /*
     * 2. Fallback: per-tensor RAM allocation (handles fragmented heaps).
     */
    if (fseek(f, (long)sizeof(Q8Header), SEEK_SET) == 0) {
        m->cfg = hdr;
        m->load_mode = LOAD_MODE_PER_TENSOR;
        m->loaded_layer = -1;
        int ok = read_q8_tensor(f, &m->token_emb, (size_t)hdr.vocab_size * (size_t)dim);
        if (ok) {
            m->layers = (LayerWeights *)calloc((size_t)n_layers, sizeof(LayerWeights));
            ok = (m->layers != NULL);
        }
        for (int l = 0; ok && l < n_layers; l++) {
            LayerWeights *lw = &m->layers[l];
            ok = alloc_layer_weights(lw, dim, hidden_dim, kv_dim) &&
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
                ok = read_q8_tensor(f, &m->wcls_own, (size_t)hdr.vocab_size * (size_t)dim);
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
    m->load_mode = LOAD_MODE_STREAMING;
    m->stream_fp = f;
    m->loaded_layer = -1;

    if (!read_q8_tensor(f, &m->token_emb, (size_t)hdr.vocab_size * (size_t)dim)) {
        free_model(m);
        return 0;
    }

    m->layers = (LayerWeights *)calloc(1, sizeof(LayerWeights));
    m->layer_offsets = (long *)malloc((size_t)n_layers * sizeof(long));
    if (!m->layers || !m->layer_offsets ||
        !alloc_layer_weights(&m->layers[0], dim, hidden_dim, kv_dim)) {
        free_model(m);
        return 0;
    }

    size_t lbytes = layer_disk_bytes(dim, hidden_dim, kv_dim);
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
        if (!read_q8_tensor(f, &m->wcls_own, (size_t)hdr.vocab_size * (size_t)dim)) {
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
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->xq.q);
    free(s->xq.s);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->key_scales);
    free(s->value_cache);
    free(s->value_scales);
    free(s->rope_cos);
    free(s->rope_sin);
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

    s->x           = (float *)calloc((size_t)dim, sizeof(float));
    s->xb          = (float *)calloc((size_t)dim, sizeof(float));
    s->xb2         = (float *)calloc((size_t)dim, sizeof(float));
    s->hb          = (float *)calloc((size_t)hidden_dim, sizeof(float));
    s->hb2         = (float *)calloc((size_t)hidden_dim, sizeof(float));
    s->xq.q        = (int8_t *)calloc((size_t)max_vec, sizeof(int8_t));
    s->xq.s        = (int32_t *)calloc((size_t)(max_vec / Q8_GROUP_SIZE), sizeof(int32_t));
    s->q           = (float *)calloc((size_t)dim, sizeof(float));
    s->k           = (float *)calloc((size_t)kv_dim, sizeof(float));
    s->v           = (float *)calloc((size_t)kv_dim, sizeof(float));
    s->att         = (float *)calloc((size_t)p->n_heads * (size_t)p->seq_len, sizeof(float));
    s->logits      = (float *)calloc((size_t)p->vocab_size, sizeof(float));
    s->key_cache   = (int8_t *)calloc(kv_cache_elems, sizeof(int8_t));
    s->key_scales  = (float *)calloc(kv_scale_elems, sizeof(float));
    s->value_cache = (int8_t *)calloc(kv_cache_elems, sizeof(int8_t));
    s->value_scales= (float *)calloc(kv_scale_elems, sizeof(float));
    s->rope_cos    = (float *)malloc(rope_elems * sizeof(float));
    s->rope_sin    = (float *)malloc(rope_elems * sizeof(float));

    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 ||
        !s->xq.q || !s->xq.s || !s->q || !s->k || !s->v ||
        !s->att || !s->logits || !s->key_cache || !s->key_scales ||
        !s->value_cache || !s->value_scales || !s->rope_cos || !s->rope_sin) {
        free_run_state(s);
        return 0;
    }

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

/* =========================================================================
 * Pure-Integer Q8_0 MatMul & Quantization Kernels
 * ========================================================================= */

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

static void quantize_vec_q8(const float *x, Q8Vec *out, int n) {
    int n_blocks = n / Q8_GROUP_SIZE;
    for (int b = 0; b < n_blocks; b++) {
        const float *xb = x + b * Q8_GROUP_SIZE;
        int8_t *qb = out->q + b * Q8_GROUP_SIZE;
        float x_max = 0.0f;
        for (int i = 0; i < Q8_GROUP_SIZE; i++) {
            float av = fabsf(xb[i]);
            if (av > x_max) {
                x_max = av;
            }
        }
        if (x_max == 0.0f) {
            out->s[b] = 0;
            memset(qb, 0, Q8_GROUP_SIZE);
            continue;
        }
        int32_t s_q16 = (int32_t)(x_max * 65536.0f + 0.5f);
        if (s_q16 == 0) {
            s_q16 = 1;
        }
        out->s[b] = s_q16;

        float inv = 127.0f / x_max;
        for (int i = 0; i < Q8_GROUP_SIZE; i++) {
            float scaled = xb[i] * inv;
            int32_t qv = (scaled >= 0.0f) ? (int32_t)(scaled + 0.5f) : (int32_t)(scaled - 0.5f);
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            qb[i] = (int8_t)qv;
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

/* =========================================================================
 * Scalar Layer Ops (RMSNorm, Softmax, INT8 KV Cache, Forward Pass)
 * ========================================================================= */

static void rmsnorm(float *o, const float *x, const float *weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= (float)size;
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

static float *forward(Model *m, RunState *s, int token, int pos) {
    Q8Header *p = &m->cfg;
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    int half_head = head_size / 2;
    int kv_dim = (dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    const float inv_sqrt_head = 1.0f / sqrtf((float)head_size);

    /* Embed input token directly from Q8 embedding table. */
    dequantize_row_q8(s->x, &m->token_emb, token, dim);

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
        rmsnorm(s->xb, s->x, lw->rms_att, dim);
        quantize_vec_q8(s->xb, &s->xq, dim);

        /* Q, K, V projections */
        matmul_q8(s->q, &s->xq, &lw->wq, dim, dim);
        matmul_q8(s->k, &s->xq, &lw->wk, dim, kv_dim);
        matmul_q8(s->v, &s->xq, &lw->wv, dim, kv_dim);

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
        matmul_q8(s->xb2, &s->xq, &lw->wo, dim, dim);
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb2[i];
        }

        /* FFN RMSNorm */
        rmsnorm(s->xb, s->x, lw->rms_ffn, dim);
        quantize_vec_q8(s->xb, &s->xq, dim);

        /* SwiGLU FFN: w2(silu(w1(x)) * w3(x)) */
        matmul_q8(s->hb,  &s->xq, &lw->w1, dim, hidden_dim);
        matmul_q8(s->hb2, &s->xq, &lw->w3, dim, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            s->hb[i] = val * s->hb2[i];
        }

        quantize_vec_q8(s->hb, &s->xq, hidden_dim);
        matmul_q8(s->xb, &s->xq, &lw->w2, hidden_dim, dim);
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb[i];
        }
    }

    /* Final RMSNorm & classifier logits */
    rmsnorm(s->x, s->x, m->rms_final, dim);
    quantize_vec_q8(s->x, &s->xq, dim);
    matmul_q8(s->logits, &s->xq, m->wcls, dim, p->vocab_size);
    return s->logits;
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
 * Print decoded token text safely to the LCD, translating any inline
 * <0x0A>, <0x09>, or <0xHH> byte tokens into clean characters.
 */
static void print_decoded_token(nio_console *csl, const char *piece) {
    char out[128];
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
            if (out_len + 2 < sizeof(out)) {
                out[out_len++] = ' ';
                out[out_len++] = ' ';
            }
        } else if (byte_val == '\n' || (byte_val >= 0x20 && byte_val <= 0x7E)) {
            if (out_len + 1 < sizeof(out)) {
                out[out_len++] = (char)byte_val;
            }
        }
    }

    if (out_len > 0) {
        out[out_len] = '\0';
        nio_printf("%s", out);
        nio_fflush(csl);
    }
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
 * Lightweight Recursive-Descent Arithmetic Evaluator (<calc> Hook)
 * ========================================================================= */

typedef struct {
    const char *p;
    int err;
    int depth;
} MathParser;

static void skip_ws(MathParser *mp) {
    while (*mp->p == ' ' || *mp->p == '\t' || *mp->p == '\n' || *mp->p == '\r') {
        mp->p++;
    }
}

static double parse_expr(MathParser *mp);

static double parse_primary(MathParser *mp) {
    skip_ws(mp);
    if (mp->err) {
        return 0.0;
    }

    if (*mp->p == '(') {
        if (++mp->depth > 32) {
            mp->err = 1;
            return 0.0;
        }
        mp->p++;
        double val = parse_expr(mp);
        skip_ws(mp);
        if (*mp->p != ')') {
            mp->err = 1;
            return 0.0;
        }
        mp->p++;
        mp->depth--;
        return val;
    }

    /* Only accept leading digit or '.' here; signs are handled by parse_unary. */
    if (!isdigit((unsigned char)*mp->p) && *mp->p != '.') {
        mp->err = 1;
        return 0.0;
    }

    char *endptr = NULL;
    double val = strtod(mp->p, &endptr);
    if (endptr == mp->p) {
        mp->err = 1;
        return 0.0;
    }
    mp->p = endptr;
    return val;
}

static double parse_unary(MathParser *mp);

static double parse_power(MathParser *mp) {
    double base = parse_primary(mp);
    skip_ws(mp);
    if (!mp->err && *mp->p == '^') {
        mp->p++;
        double exp_val = parse_unary(mp);
        if (!mp->err) {
            base = pow(base, exp_val);
        }
    }
    return base;
}

static double parse_unary(MathParser *mp) {
    skip_ws(mp);
    if (mp->err) {
        return 0.0;
    }
    if (*mp->p == '+') {
        mp->p++;
        return parse_unary(mp);
    }
    if (*mp->p == '-') {
        mp->p++;
        return -parse_unary(mp);
    }
    return parse_power(mp);
}

static double parse_term(MathParser *mp) {
    double left = parse_unary(mp);
    for (;;) {
        skip_ws(mp);
        if (mp->err) {
            return 0.0;
        }
        char op = *mp->p;
        if (op != '*' && op != '/') {
            break;
        }
        mp->p++;
        double right = parse_unary(mp);
        if (mp->err) {
            return 0.0;
        }
        if (op == '*') {
            left *= right;
        } else {
            if (right == 0.0) {
                mp->err = 2; /* division by zero */
                return 0.0;
            }
            left /= right;
        }
    }
    return left;
}

static double parse_expr(MathParser *mp) {
    double left = parse_term(mp);
    for (;;) {
        skip_ws(mp);
        if (mp->err) {
            return 0.0;
        }
        char op = *mp->p;
        if (op != '+' && op != '-') {
            break;
        }
        mp->p++;
        double right = parse_term(mp);
        if (mp->err) {
            return 0.0;
        }
        if (op == '+') {
            left += right;
        } else {
            left -= right;
        }
    }
    return left;
}

static double eval_math_expr(const char *expr, int *err) {
    MathParser mp;
    mp.p = expr;
    mp.err = 0;
    mp.depth = 0;

    if (!expr) {
        if (err) *err = 1;
        return 0.0;
    }

    double val = parse_expr(&mp);
    skip_ws(&mp);
    if (!mp.err && *mp.p != '\0') {
        mp.err = 1;
    }
    if (!mp.err && !isfinite(val)) {
        mp.err = 3;
    }
    if (err) {
        *err = mp.err;
    }
    return mp.err ? 0.0 : val;
}

static void format_calc_result(double val, char *buf, size_t cap) {
    if (fabs(val) < 1e-12) {
        val = 0.0;
    }
    double rounded = round(val);
    if (fabs(val - rounded) < 1e-9 && fabs(rounded) < 1e15) {
        snprintf(buf, cap, "%.0f", rounded);
    } else {
        snprintf(buf, cap, "%.6g", val);
    }
}

/* =========================================================================
 * Generation Loop with <calc>...</calc> State Machine
 * ========================================================================= */

typedef enum {
    CALC_STATE_NORMAL = 0,
    CALC_STATE_IN_CALC = 1
} CalcState;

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

/*
 * Handle a newly sampled piece while in CALC_STATE_NORMAL.
 * Returns 1 to continue generation, 0 if a stop sequence was encountered.
 */
static int handle_normal_piece(nio_console *csl, const char *piece,
                               CalcState *calc_state, char *tail_buf,
                               size_t tail_cap, char *calc_expr_buf,
                               size_t calc_buf_cap, size_t *calc_len) {
    append_tail(tail_buf, tail_cap, piece);
    if (has_stop_sequence(tail_buf)) {
        return 0;
    }
    if (strcmp(piece, CALC_CLOSE_TAG) != 0) {
        print_decoded_token(csl, piece);
    }

    char *tag = strstr(tail_buf, CALC_OPEN_TAG);
    if (tag != NULL) {
        /* Transition to IN_CALC and preserve any chars after "<calc>". */
        *calc_state = CALC_STATE_IN_CALC;
        *calc_len = 0;
        calc_expr_buf[0] = '\0';
        const char *after = tag + strlen(CALC_OPEN_TAG);
        if (*after != '\0') {
            size_t alen = strlen(after);
            size_t max_keep = (calc_buf_cap > 1) ? (calc_buf_cap - 1) : 0;
            if (alen > CALC_MAX_EXPR + 8) {
                alen = CALC_MAX_EXPR + 8;
            }
            if (alen > max_keep) {
                alen = max_keep;
            }
            memcpy(calc_expr_buf, after, alen);
            calc_expr_buf[alen] = '\0';
            *calc_len = alen;
        }
        tail_buf[0] = '\0';
    }
    return 1;
}

/*
 * Resolve a closed <calc>expr</calc> block:
 *   1. Evaluate `expr` in C via eval_math_expr().
 *   2. Print the resolved expression & result visibly to the LCD.
 *   3. Tokenize `" = <res></calc>"` and feed through forward() to update the
 *      KV cache before resuming autoregressive generation.
 */
static float *resolve_and_inject_calc(Model *m, RunState *s, const Tokenizer *tok,
                                      nio_console *csl, const char *expr,
                                      int *pos, int steps, int *last_token,
                                      int *aborted) {
    int err = 0;
    double res = eval_math_expr(expr, &err);

    char val_str[32];
    if (err == 0) {
        format_calc_result(res, val_str, sizeof(val_str));
    } else {
        snprintf(val_str, sizeof(val_str), "ERR");
    }

    char inject_str[64];
    snprintf(inject_str, sizeof(inject_str), " = %s%s", val_str, CALC_CLOSE_TAG);

    /* Display resolved tool call clearly on the LCD. */
    nio_printf(" [calc: %s = %s] ", expr, val_str);
    nio_fflush(csl);

    int inject_tokens[64];
    int n_inj = encode_text(tok, inject_str, 0, 0, inject_tokens, 64);
    float *logits = NULL;

    for (int i = 0; i < n_inj && *pos < steps; i++) {
        if (isKeyPressed(KEY_NSPIRE_ESC)) {
            *aborted = 1;
            break;
        }
        logits = forward(m, s, inject_tokens[i], *pos);
        (*pos)++;
        *last_token = inject_tokens[i];
    }
    return logits;
}

static void run_generation(Model *m, RunState *s, const Tokenizer *tok,
                           nio_console *csl, const char *prompt) {
    int prompt_tokens[MAX_SEQ_LEN];
    int num_prompt = encode_text(tok, prompt, 1, tok->is_chat_v12 ? 0 : 1,
                                 prompt_tokens, MAX_SEQ_LEN - 1);
    if (num_prompt <= 0) {
        return;
    }

    int steps = m->cfg.seq_len;
    if (steps > num_prompt + MAX_GEN_TOKENS) {
        steps = num_prompt + MAX_GEN_TOKENS;
    }

    /* Start SP804 Timer 1 (32,768 Hz free-running 32-bit down-counter). */
    uint32_t saved_load = TIMER1_LOAD;
    uint32_t saved_ctrl = TIMER1_CTRL;
    TIMER1_CTRL = 0;
    TIMER1_LOAD = 0xFFFFFFFFu;
    TIMER1_CTRL = 0x82u;
    uint32_t t_start = TIMER1_VALUE;

    int token = prompt_tokens[0];
    int pos = 0;
    int gen_count = 0;
    int aborted = 0;

    CalcState calc_state = CALC_STATE_NORMAL;
    char tail_buf[32] = {0};
    char calc_expr_buf[CALC_MAX_EXPR + 16] = {0};
    size_t calc_len = 0;

    while (pos < steps) {
        if (isKeyPressed(KEY_NSPIRE_ESC)) {
            aborted = 1;
            break;
        }

        float *logits = forward(m, s, token, pos);
        pos++;

        int next;
        if (pos < num_prompt) {
            next = prompt_tokens[pos];
            token = next;
            continue;
        }

        next = argmax(logits, m->cfg.vocab_size);
        if (is_stop_token(tok, next)) {
            break;
        }

        const char *piece = decode_token(tok, token, next);
        if (is_stop_piece(piece)) {
            break;
        }
        gen_count++;
        token = next;

        if (calc_state == CALC_STATE_NORMAL) {
            if (!handle_normal_piece(csl, piece, &calc_state, tail_buf,
                                     sizeof(tail_buf), calc_expr_buf,
                                     sizeof(calc_expr_buf), &calc_len)) {
                break;
            }
        } else {
            /* CALC_STATE_IN_CALC: buffer characters until "</calc>" or safety cap. */
            size_t plen = strlen(piece);
            size_t room = (sizeof(calc_expr_buf) - 1) - calc_len;
            size_t copy_n = (plen < room) ? plen : room;
            memcpy(calc_expr_buf + calc_len, piece, copy_n);
            calc_len += copy_n;
            calc_expr_buf[calc_len] = '\0';

            char *close_tag = strstr(calc_expr_buf, CALC_CLOSE_TAG);
            if (close_tag != NULL) {
                *close_tag = '\0';
                float *inj_logits = resolve_and_inject_calc(
                    m, s, tok, csl, calc_expr_buf, &pos, steps, &token, &aborted);
                calc_state = CALC_STATE_NORMAL;
                calc_len = 0;
                calc_expr_buf[0] = '\0';
                tail_buf[0] = '\0';

                if (aborted || pos >= steps || !inj_logits) {
                    break;
                }
                /* Sample the next token from the injected tool-result logits. */
                int after_calc = argmax(inj_logits, m->cfg.vocab_size);
                if (is_stop_token(tok, after_calc)) {
                    break;
                }
                const char *after_piece = decode_token(tok, token, after_calc);
                if (is_stop_piece(after_piece)) {
                    break;
                }
                gen_count++;
                token = after_calc;
                if (!handle_normal_piece(csl, after_piece, &calc_state, tail_buf,
                                         sizeof(tail_buf), calc_expr_buf,
                                         sizeof(calc_expr_buf), &calc_len)) {
                    break;
                }
            } else if (calc_len >= CALC_MAX_EXPR) {
                nio_printf(" [calc limit] ");
                nio_fflush(csl);
                calc_state = CALC_STATE_NORMAL;
                calc_len = 0;
                calc_expr_buf[0] = '\0';
                tail_buf[0] = '\0';
            }
        }
    }

    uint32_t t_end = TIMER1_VALUE;
    TIMER1_CTRL = 0;
    TIMER1_LOAD = saved_load;
    TIMER1_CTRL = saved_ctrl;

    uint32_t elapsed_ticks = t_start - t_end;
    if (elapsed_ticks == 0) {
        elapsed_ticks = 1;
    }
    uint64_t elapsed_ms = ((uint64_t)elapsed_ticks * 1000ULL) / TIMER1_HZ;
    uint64_t tok_s_x100 = ((uint64_t)gen_count * TIMER1_HZ * 100ULL) / (uint64_t)elapsed_ticks;
    uint64_t tot_tok = (uint64_t)(num_prompt + gen_count);
    uint64_t tot_s_x100 = (tot_tok * TIMER1_HZ * 100ULL) / (uint64_t)elapsed_ticks;

    nio_printf("\n[%s%d gen (+%d in) in %lu ms | %lu.%02lu gen, %lu.%02lu tot tok/s]\n",
               aborted ? "aborted, " : "",
               gen_count, num_prompt, (unsigned long)elapsed_ms,
               (unsigned long)(tok_s_x100 / 100ULL),
               (unsigned long)(tok_s_x100 % 100ULL),
               (unsigned long)(tot_s_x100 / 100ULL),
               (unsigned long)(tot_s_x100 % 100ULL));
    nio_fflush(csl);
}

/* Direct /calc <expr> test command: evaluates expression and verifies KV injection. */
static void run_calc_command(Model *m, RunState *s, const Tokenizer *tok,
                             nio_console *csl, const char *expr) {
    int err = 0;
    double res = eval_math_expr(expr, &err);
    char val_str[32];

    if (err == 2) {
        nio_printf("calc error: division by zero\n");
        nio_fflush(csl);
        return;
    } else if (err != 0) {
        nio_printf("calc error: invalid expression\n");
        nio_fflush(csl);
        return;
    }

    format_calc_result(res, val_str, sizeof(val_str));
    nio_printf("= %s\n", val_str);

    /* Feed "<calc>expr = val</calc>" through forward() from pos=0 to verify KV injection. */
    char seq_buf[160];
    snprintf(seq_buf, sizeof(seq_buf), "%s%s = %s%s",
             CALC_OPEN_TAG, expr, val_str, CALC_CLOSE_TAG);

    int tokens[MAX_SEQ_LEN];
    int n_tok = encode_text(tok, seq_buf, 1, 0, tokens, MAX_SEQ_LEN);
    int pos = 0;
    for (int i = 0; i < n_tok && pos < m->cfg.seq_len; i++) {
        forward(m, s, tokens[i], pos);
        pos++;
    }
    nio_printf("[KV inject OK: %d tokens fed, pos=%d]\n", n_tok, pos);
    nio_fflush(csl);
}

/* =========================================================================
 * Interactive Entry Point
 * ========================================================================= */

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

static void exit_pause(nio_console *console) {
    nio_printf("\nPress any key to exit...\n");
    nio_fflush(console);
    wait_no_key_pressed();
    wait_key_pressed();
    wait_no_key_pressed();
    nio_free(console);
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
        *model_path = EN_MODEL_PATH;
        *tok_path = EN_TOKENIZER_PATH;
    } else if (lang == LANG_FR) {
        *model_path = FR_MODEL_PATH;
        *tok_path = FR_TOKENIZER_PATH;
    } else {
        *model_path = LEGACY_MODEL_PATH;
        *tok_path = LEGACY_TOKENIZER_PATH;
    }
}

static const char *lang_code(LangPack lang) {
    if (lang == LANG_EN) return "EN";
    if (lang == LANG_FR) return "FR";
    return "ROOT";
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
                              Tokenizer *tok, nio_console *csl) {
    const char *mpath = NULL;
    const char *tpath = NULL;
    get_lang_paths(lang, &mpath, &tpath);

    nio_printf("Loading [%s] %s...\n", lang_code(lang), mpath);
    nio_fflush(csl);
    if (!load_model(mpath, m)) {
        nio_printf("ERROR: Failed to load %s!\n", mpath);
        nio_fflush(csl);
        return 0;
    }
    nio_printf("Model: dim=%ld L=%ld H=%ld V=%ld seq=%ld [%s]\n",
               (long)m->cfg.dim, (long)m->cfg.n_layers,
               (long)m->cfg.n_heads, (long)m->cfg.vocab_size,
               (long)m->cfg.seq_len, load_mode_name(m->load_mode));

    nio_printf("Loading [%s] %s...\n", lang_code(lang), tpath);
    nio_fflush(csl);
    if (!load_tokenizer(tpath, tok, m->cfg.vocab_size)) {
        nio_printf("ERROR: Failed to load %s!\n", tpath);
        nio_fflush(csl);
        free_model(m);
        return 0;
    }
    nio_printf("Tokenizer: V=%ld [%s]\n",
               (long)tok->vocab_size, tok->is_chat_v12 ? "v1.2 chat" : "legacy");

    if (!alloc_run_state(s, &m->cfg)) {
        nio_printf("ERROR: Out of memory allocating RunState!\n");
        nio_fflush(csl);
        free_tokenizer(tok);
        free_model(m);
        return 0;
    }
    return 1;
}

static int select_startup_language(nio_console *csl, LangPack *out_lang) {
    int has_en = lang_pack_available(LANG_EN);
    int has_fr = lang_pack_available(LANG_FR);
    int has_legacy = lang_pack_available(LANG_LEGACY);

    if (has_en && has_fr) {
        char choice_buf[32];
        for (;;) {
            wait_no_key_pressed();
            nio_printf("Select language: [1] English  [2] Francais: ");
            nio_fflush(csl);
            if (!nio_fgets(choice_buf, (int)sizeof(choice_buf), csl)) {
                nio_printf("\n");
                continue;
            }
            char *c = trim_whitespace(choice_buf);
            if (c[0] == '\0' || strcmp(c, "1") == 0 ||
                strcmp(c, "en") == 0 || strcmp(c, "EN") == 0) {
                *out_lang = LANG_EN;
                return 1;
            }
            if (strcmp(c, "2") == 0 ||
                strcmp(c, "fr") == 0 || strcmp(c, "FR") == 0) {
                *out_lang = LANG_FR;
                return 1;
            }
            if (strcmp(c, "/quit") == 0 || strcmp(c, "/exit") == 0) {
                return 0;
            }
            nio_printf("Invalid choice. Enter 1 (en) or 2 (fr).\n");
        }
    } else if (has_en) {
        *out_lang = LANG_EN;
        return 1;
    } else if (has_fr) {
        *out_lang = LANG_FR;
        return 1;
    } else if (has_legacy) {
        *out_lang = LANG_LEGACY;
        return 1;
    }

    nio_printf("ERROR: No model pack found!\n");
    nio_printf("Expected /documents/nspire-llm/en/ and/or fr/\n");
    nio_printf("(with model_q8.bin.tns and tokenizer.bin.tns)\n");
    nio_fflush(csl);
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

int main(void) {
    nio_console console;
    Model model;
    RunState state;
    Tokenizer tok;
    LangPack active_lang = LANG_EN;

    memset(&model, 0, sizeof(model));
    memset(&state, 0, sizeof(state));
    memset(&tok, 0, sizeof(tok));

    if (!nio_init(&console, NIO_MAX_COLS, NIO_MAX_ROWS, 0, 0,
                  NIO_COLOR_BLACK, NIO_COLOR_WHITE, true)) {
        return 1;
    }
    nio_set_default(&console);

    nio_printf("nAI v1.2: Offline STEM LLM + <calc> [%s %s]\n",
               BUILD_TARGET_TAG, BUILD_KERNEL_TAG);
    nio_printf("===========================================\n");

    if (!select_startup_language(&console, &active_lang)) {
        exit_pause(&console);
        return 1;
    }

    if (!load_language_pack(active_lang, &model, &state, &tok, &console)) {
        exit_pause(&console);
        return 1;
    }

    nio_printf("Ready! Commands: /lang <en|fr>, /demo, /calc <expr>, /quit\n");
    nio_printf("(Hold ESC during generation to stop early)\n");
    nio_fflush(&console);

    char prompt_buf[192];
    char formatted_prompt[224];
    for (;;) {
        wait_no_key_pressed();
        if (active_lang == LANG_LEGACY) {
            nio_printf(tok.is_chat_v12 ? "\n[v1.2]> " : "\n> ");
        } else {
            nio_printf("\n[%s]> ", lang_code(active_lang));
        }
        nio_fflush(&console);

        if (!nio_fgets(prompt_buf, (int)sizeof(prompt_buf), &console)) {
            nio_printf("\n");
            continue;
        }

        char *cmd = trim_whitespace(prompt_buf);
        if (cmd[0] == '\0') {
            continue;
        }

        if (strcmp(cmd, "/quit") == 0 || strcmp(cmd, "/exit") == 0) {
            break;
        } else if (strncmp(cmd, "/lang", 5) == 0 &&
                   (cmd[5] == '\0' || isspace((unsigned char)cmd[5]))) {
            char *arg = trim_whitespace(cmd + 5);
            LangPack target;
            if (strcmp(arg, "en") == 0 || strcmp(arg, "EN") == 0) {
                target = LANG_EN;
            } else if (strcmp(arg, "fr") == 0 || strcmp(arg, "FR") == 0) {
                target = LANG_FR;
            } else {
                nio_printf("Usage: /lang <en|fr> (current: %s)\n", lang_code(active_lang));
                nio_fflush(&console);
                continue;
            }

            if (target == active_lang) {
                nio_printf("Already using %s.\n", lang_code(active_lang));
                nio_fflush(&console);
                continue;
            }

            if (!lang_pack_available(target)) {
                nio_printf("ERROR: %s pack missing under /documents/nspire-llm/%s/\n",
                           lang_code(target), (target == LANG_EN) ? "en" : "fr");
                nio_fflush(&console);
                continue;
            }

            /* Free current model & RunState first to stay within 24 MB heap limit. */
            free_run_state(&state);
            free_tokenizer(&tok);
            free_model(&model);

            if (load_language_pack(target, &model, &state, &tok, &console)) {
                active_lang = target;
                nio_printf("Switched to %s.\n", lang_code(active_lang));
                nio_fflush(&console);
            } else {
                nio_printf("Failed to switch; restoring %s...\n", lang_code(active_lang));
                if (!load_language_pack(active_lang, &model, &state, &tok, &console)) {
                    nio_printf("ERROR: Could not restore %s!\n", lang_code(active_lang));
                    exit_pause(&console);
                    return 1;
                }
            }
        } else if (strcmp(cmd, "/demo") == 0) {
            const char *demo_p = tok.is_chat_v12 ? DEMO_PROMPT_V12 : lang_demo_prompt(active_lang);
            run_generation(&model, &state, &tok, &console, demo_p);
        } else if (strncmp(cmd, "/calc", 5) == 0 &&
                   (cmd[5] == '\0' || isspace((unsigned char)cmd[5]))) {
            char *expr = trim_whitespace(cmd + 5);
            if (expr[0] == '\0') {
                nio_printf("Usage: /calc <arithmetic expression>\n");
                nio_fflush(&console);
            } else {
                run_calc_command(&model, &state, &tok, &console, expr);
            }
        } else {
            format_stem_prompt(active_lang, &tok, cmd, formatted_prompt, sizeof(formatted_prompt));
            run_generation(&model, &state, &tok, &console, formatted_prompt);
        }
    }

    free_run_state(&state);
    free_tokenizer(&tok);
    free_model(&model);
    wait_no_key_pressed();
    nio_free(&console);
    return 0;
}
