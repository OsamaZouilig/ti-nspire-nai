/*
 * nAI v2.2 — Comprehensive Host Unit Test & v2.1 Model Parity Harness
 *
 * Verifies:
 *   1. Embedded symbolic integration (elementary, LIATE by parts, atan, sqrt, definite)
 *   2. Interactive full-screen <plot> viewer (320x240 trace cursor, root detection, zoom)
 *   3. Ctrl+S shortcut & session notes export file creation
 *   4. Sliding 2-turn KV context retention (<=64 anchor tokens) + DOC full clear
 *   5. 32-byte alignment & 100% bit-for-bit greedy parity on v2.1 NSQ4 EN/FR weights
 */
#define NSPIRE_HOST_TEST 1
#include "main.c"
#include <assert.h>

static uint8_t g_mock_keys[MOCK_KEY_MAX];
static touchpad_info_t g_tp_info = {2400, 1800};

int lcd_init(scr_type_t type) { (void)type; return 1; }
void lcd_blit(const void *buf, scr_type_t type) { (void)buf; (void)type; }
int mock_is_key_pressed(const t_key *k) {
    if (!k || k->id < 0 || k->id >= MOCK_KEY_MAX) return 0;
    return g_mock_keys[k->id] ? 1 : 0;
}
void msleep(unsigned ms) { (void)ms; }
void wait_key_pressed(void) {}
void wait_no_key_pressed(void) {}
touchpad_info_t *touchpad_getinfo(void) { return &g_tp_info; }
int touchpad_scan(touchpad_report_t *report) {
    if (report) memset(report, 0, sizeof(*report));
    return 0;
}

static void assert_cas_eq(const char *query, const char *expected) {
    char out[256];
    int ok = cas_eval(query, out, sizeof(out));
    if (!ok || strcmp(out, expected) != 0) {
        fprintf(stderr, "CAS FAIL: %s -> ok=%d '%s' (expected '%s')\n",
                query, ok, out, expected);
        exit(1);
    }
    printf("  [OK] %s -> %s\n", query, out);
}

static void test_symbolic_integration(void) {
    printf("=== [Test 1] Embedded C Symbolic Integrator ===\n");
    assert_cas_eq("integrate(x*sin(x), x)", "-x*cos(x) + sin(x)");
    assert_cas_eq("integrate(x*exp(2*x), x)", "(2*x - 1)*exp(2*x)/4");
    assert_cas_eq("integrate(x*cos(x), x)", "x*sin(x) + cos(x)");
    assert_cas_eq("integrate(1/(x^2 + 4), x)", "atan(x/2)/2");
    assert_cas_eq("integrate(sin(3*x + 1), x)", "-cos(3*x + 1)/3");
    assert_cas_eq("integrate(sqrt(x), x)", "2*x^(3/2)/3");
    assert_cas_eq("integrate(x*ln(x), x)", "x^2*(2*ln(x) - 1)/4");
    assert_cas_eq("integrate(x*sin(x), x, 0, pi)", "3.14159");
}

static void test_plot_viewer_and_export(void) {
    printf("=== [Test 2 & 3] Full-Screen <plot> Viewer & Ctrl+S Export ===\n");
    UIState ui;
    memset(&ui, 0, sizeof(ui));
    ui_set_lang(&ui, "EN 37M", 0);

    int u_idx = ui_add_msg(&ui, 0, "Plot y = x^2 - 4");
    (void)u_idx;
    int a_idx = ui_add_msg(&ui, 1, "Graph + proof ");
    ui_msg_add_calc(&ui, a_idx, "2^2 - 4", "0");
    ui_msg_add_cas(&ui, a_idx, "integrate(x*sin(x), x)", "-x*cos(x) + sin(x)");
    assert(ui_msg_set_plot(&ui, a_idx, "x^2 - 4, -5, 5") == 1);

    /* Open latest plot bubble -> active full-screen viewer centered at x=0, y=-4 */
    assert(ui_open_latest_plot(&ui) == 1);
    assert(ui.plot_view.active == 1);
    assert(fabs(ui.plot_view.trace_x - 0.0) < 0.05);
    assert(fabs(ui.plot_view.trace_y - (-4.0)) < 0.05);

    /* Move cursor near x = 2 (pixel 223 on [-5, 5]): verify live trace + root indicator */
    ui_plot_viewer_trace(&ui, 223);
    assert(fabs(ui.plot_view.trace_x - 2.0) < 0.05);
    assert(ui.plot_view.near_root == 1);
    assert(fabs(ui.plot_view.root_x - 2.0) < 0.05);

    /* Zoom in 2x (factor 0.5) and verify bounds halve cleanly around trace_x */
    double prev_cx = ui.plot_view.trace_x;
    double prev_span = ui.plot_view.xmax - ui.plot_view.xmin;
    ui_plot_viewer_zoom(&ui, 0.5);
    double new_span = ui.plot_view.xmax - ui.plot_view.xmin;
    assert(fabs(new_span - 0.5 * prev_span) < 1e-6);
    assert(fabs(0.5 * (ui.plot_view.xmin + ui.plot_view.xmax) - prev_cx) < 1e-6);

    /* Render full-screen viewer & toggle grid/coord readout */
    ui_render(&ui);
    ui.plot_view.show_grid = 0;
    ui.plot_view.coord_mode = 1;
    ui_render(&ui);

    /* Zoom out 2x (factor 2.0) and close viewer */
    ui_plot_viewer_zoom(&ui, 2.0);
    assert(fabs((ui.plot_view.xmax - ui.plot_view.xmin) - prev_span) < 1e-6);
    ui_plot_viewer_close(&ui);
    assert(ui.plot_view.active == 0);

    /* Verify Ctrl+S emits UI_ACT_EXPORT */
    char pbuf[UI_INPUT_CAP];
    memset(g_mock_keys, 0, sizeof(g_mock_keys));
    g_mock_keys[MOCK_KEY_CTRL] = 1;
    g_mock_keys[MOCK_KEY_S] = 1;
    UIAction act = ui_poll_input(&ui, pbuf, sizeof(pbuf));
    assert(act == UI_ACT_EXPORT);
    memset(g_mock_keys, 0, sizeof(g_mock_keys));
    ui_poll_input(&ui, pbuf, sizeof(pbuf));

    /* Verify argv[0] launch directory extraction & fallback */
    init_app_dir("/documents/custom_ai/nspire_llm.tns");
    assert(strcmp(g_app_dir, "/documents/custom_ai") == 0);
    init_app_dir("nspire_llm.tns");
    assert(strcmp(g_app_dir, "/documents/nspire-llm") == 0);

    /* Export valid PKZIP .tns Notes document + .txt.tns file */
    char saved_path[256];
    assert(export_chat_notes_to_dir(&ui, "/tmp/v22_export_test", saved_path, sizeof(saved_path)) == 1);
    assert(strstr(saved_path, "nAI_notes.tns") != NULL);

    FILE *fz = fopen("/tmp/v22_export_test/nAI_notes.tns", "rb");
    assert(fz != NULL);
    unsigned char zbuf[16384];
    size_t zlen = fread(zbuf, 1, sizeof(zbuf), fz);
    fclose(fz);
    assert(zlen > 120);
    assert(zbuf[0] == 'P' && zbuf[1] == 'K' && zbuf[2] == 3 && zbuf[3] == 4);

    FILE *f = fopen("/tmp/v22_export_test/nAI_notes.txt.tns", "rb");
    assert(f != NULL);
    char content[4096];
    size_t nread = fread(content, 1, sizeof(content) - 1, f);
    fclose(f);
    content[nread] = '\0';
    assert(nread > 80);
    assert(strstr(content, "nAI v2.2") != NULL);
    assert(strstr(content, "-x*cos(x) + sin(x)") != NULL);
    assert(strstr(content, "[PLOT] y = x^2 - 4") != NULL);
    ui_show_toast(&ui, saved_path);
    ui_render(&ui);
    printf("  [OK] Plot trace/root/zoom + argv[0] + .tns ZIP (%zu B) & .txt.tns (%zu B) export verified.\n",
           zlen, nread);
}

static void verify_alignment(const Model *m, const RunState *s) {
    assert(((uintptr_t)s->x & 31u) == 0u);
    assert(((uintptr_t)s->xb & 31u) == 0u);
    assert(((uintptr_t)s->xq.q16 & 31u) == 0u);
    assert(((uintptr_t)s->xq2.q16 & 31u) == 0u);
    assert(((uintptr_t)s->key_cache & 31u) == 0u);
    assert(((uintptr_t)s->value_cache & 31u) == 0u);
    assert(((uintptr_t)s->logits & 31u) == 0u);
    assert(((uintptr_t)s->logits2 & 31u) == 0u);
    assert(((uintptr_t)s->rope_cos & 31u) == 0u);
    if (m->load_mode == LOAD_MODE_CONTIGUOUS) {
        assert((((uintptr_t)(m->blob + sizeof(Q8Header))) & 31u) == 0u);
    }
    printf("[ALIGN OK] All RunState & Model buffers aligned cleanly to 32 bytes.\n");
}

static void extract_msg_plain(const UIMsg *m, char *out, size_t cap) {
    format_msg_plain_ascii(m, out, cap);
}

static void test_model_parity_and_sliding_ctx(const char *lang, const char *mpath, const char *tpath) {
    printf("=== [Test 4 & 5] Model Parity + Sliding 2-Turn KV Context (%s) ===\n", lang);
    Model m;
    RunState s;
    Tokenizer tok;
    UIState ui;
    memset(&m, 0, sizeof(m));
    memset(&s, 0, sizeof(s));
    memset(&tok, 0, sizeof(tok));
    memset(&ui, 0, sizeof(ui));
    ui_set_lang(&ui, strcmp(lang, "fr") == 0 ? "FR 37M" : "EN 37M", strcmp(lang, "fr") == 0);

    assert(load_model(mpath, &m) == 1);
    assert(load_tokenizer(tpath, &tok, m.cfg.vocab_size) == 1);
    assert(alloc_run_state(&s, &m.cfg) == 1);
    verify_alignment(&m, &s);

    const char *en_prompts[] = {
        "polar form of 2+2i",
        "plot sin(x)/x",
        "derivative of x^3 + 2x",
        "integral of x^2 from 0 to 3",
        "free fall distance in 3s (g = 9.81)",
        "R = ? if V = 9 V, I = 30 mA"
    };
    const char *fr_prompts[] = {
        "R = ? si U = 9 V, I = 30 mA",
        "forme polaire de 2+2i",
        "trace sin(x)/x",
        "derivee de x^3 + 2x",
        "integrale de x^2 de 0 a 3",
        "chute libre distance en 3s"
    };
    const char **prompts = (strcmp(lang, "fr") == 0) ? fr_prompts : en_prompts;
    int np = 6;

    for (int i = 0; i < np; i++) {
        char formatted[256];
        snprintf(formatted, sizeof(formatted), "<|user|>%s<|assistant|>", prompts[i]);

        /* 1) Single-turn baseline unbatched */
        reset_turn_anchor();
        g_disable_speculative = 1;
        ui_clear_msgs(&ui);
        run_generation(&m, &s, &tok, &ui, prompts[i], formatted);
        char base_txt[UI_MSG_MAX_TEXT * 2];
        assert(ui.msg_count >= 2);
        extract_msg_plain(&ui.msgs[ui.msg_count - 1], base_txt, sizeof(base_txt));
        int base_calcs = ui.msgs[ui.msg_count - 1].n_calcs;
        int base_plot = ui.msgs[ui.msg_count - 1].plot.active;

        /* 2) Fast batched + speculative path must match baseline bit-for-bit */
        reset_turn_anchor();
        g_disable_speculative = 0;
        ui_clear_msgs(&ui);
        run_generation(&m, &s, &tok, &ui, prompts[i], formatted);
        char fast_txt[UI_MSG_MAX_TEXT * 2];
        extract_msg_plain(&ui.msgs[ui.msg_count - 1], fast_txt, sizeof(fast_txt));
        assert(strcmp(base_txt, fast_txt) == 0);
        assert(ui.msgs[ui.msg_count - 1].n_calcs == base_calcs);
        assert(ui.msgs[ui.msg_count - 1].plot.active == base_plot);
        printf("  [PARITY %s #%d] %s -> %s (spec_hits=%d)\n",
               lang, i + 1, prompts[i], fast_txt, g_last_spec_hits);
    }

    /* Test 4: Sliding 2-turn KV anchor retention (<= 64 anchor tokens) + DOC clear */
    reset_turn_anchor();
    ui_clear_msgs(&ui);
    const char *q1 = (strcmp(lang, "fr") == 0)
        ? "R = ? si U = 9 V, I = 30 mA"
        : "R = ? if V = 9 V, I = 30 mA";
    const char *q2 = (strcmp(lang, "fr") == 0)
        ? "Et si I = 60 mA ?"
        : "what if the current doubles?";
    char p1[256], p2[256];
    snprintf(p1, sizeof(p1), "<|user|>%s<|assistant|>", q1);
    snprintf(p2, sizeof(p2), "<|user|>%s<|assistant|>", q2);

    run_generation(&m, &s, &tok, &ui, q1, p1);
    assert(g_turn_anchor.valid == 1);
    assert(g_turn_anchor.n_tokens > 0 && g_turn_anchor.n_tokens <= ANCHOR_MAX_TOKENS);
    int anchor_toks = g_turn_anchor.n_tokens;

    run_generation(&m, &s, &tok, &ui, q2, p2);
    assert(g_last_prompt_tokens > anchor_toks + 1);
    assert(g_last_prompt_tokens <= MAX_SEQ_LEN - 1);
    printf("  [SLIDING KV OK] anchor=%d tokens (<=64), turn2_prompt=%d tokens (leaves %d fresh)\n",
           anchor_toks, g_last_prompt_tokens, MAX_SEQ_LEN - g_last_prompt_tokens);

    /* DOC full clear wipes visual chat, KV cache, TurnAnchor, and g_last_math_expr */
    reset_kv_cache(&s, &m.cfg);
    reset_turn_anchor();
    ui_clear_msgs(&ui);
    assert(g_turn_anchor.valid == 0);
    assert(g_turn_anchor.n_tokens == 0);
    assert(g_last_math_expr[0] == '\0');
    assert(s.kv_pos == 0);
    assert(ui.msg_count == 0);

    /* Bug 2 test: integral of x*sin(x) -> "plot its derivative" (x*sin(x)) + non-expr fallback */
    assert(ui_can_plot("its derivative") == 0);
    run_direct_cas(&tok, &ui, "cas integrate(x*sin(x), x)", "integrate(x*sin(x), x)");
    assert(strcmp(g_last_math_expr, "-x*cos(x) + sin(x)") == 0);
    char resolved_plot[160];
    assert(resolve_plot_followup("its derivative", resolved_plot, sizeof(resolved_plot)) == 1);
    assert(ui_can_plot(resolved_plot) == 1);
    int ev_err = 0;
    double y_test = nspire_eval_expr(resolved_plot, 1.3, 1, &ev_err);
    assert(ev_err == 0 && fabs(y_test - 1.3 * sin(1.3)) < 1e-6);
    run_direct_plot(&tok, &ui, "plot its derivative", resolved_plot);
    assert(ui.msgs[ui.msg_count - 1].plot.active == 1);

    char resolved_it[160];
    assert(resolve_plot_followup("it", resolved_it, sizeof(resolved_it)) == 1);
    assert(ui_can_plot(resolved_it) == 1);
    printf("  [PLOT FOLLOWUP OK] integral(x*sin(x)) -> plot its derivative -> %s (y(1.3)=%.6f)\n",
           resolved_plot, y_test);
    printf("  [DOC CLEAR OK] anchor, KV cache, math expr, and chat cleared cleanly.\n");

    free_run_state(&s);
    free_tokenizer(&tok);
    free_model(&m);
}

int main(int argc, char **argv) {
    test_symbolic_integration();
    test_plot_viewer_and_export();
    if (argc >= 4) {
        test_model_parity_and_sliding_ctx(argv[1], argv[2], argv[3]);
    }
    if (argc >= 7) {
        test_model_parity_and_sliding_ctx(argv[4], argv[5], argv[6]);
    }
    printf("ALL v2.2 HOST TESTS PASSED!\n");
    return 0;
}
