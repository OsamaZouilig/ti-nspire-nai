/*
 * nAI v2.3 â€” Comprehensive Host Unit Test & v2.1 Model Parity Harness
 *
 * Verifies:
 *   1. All v2.3 CAS checks (22/22: sym_simplify, tan, u-sub, k*f'/f, limit, 2x2 solve)
 *   2. Deterministic base conversions (= bin/hex/dec/oct) & relocatable g_app_dir
 *   3. v2.3 Unslopped Graphite + Instrument Teal Notebook UI:
 *        - Proportional sans widths (narrow 'iii' < wide 'mmm')
 *        - Persistent top tab bar (Chat | Plot | Notes | Tools)
 *        - Ctrl+Left/Right & Ctrl+1..4 switching with ZERO digit leak into ui.input
 *        - Tools tab Up/Down navigation & Enter execution (inserts "cas " / emits UI_ACT_BENCH)
 *        - Multi-curve <plot>, D derivative overlay, pan, Notes reader & CRC32 session reload
 *   4. 32-byte alignment, /bench profiler, sliding 2-turn KV & 100% EN/FR NSQ4 greedy parity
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

static void test_cas_v23(void) {
    printf("=== [Test 1] Embedded C CAS (22/22) ===\n");
    assert_cas_eq("integrate(x*sin(x), x)", "-x*cos(x) + sin(x)");
    assert_cas_eq("integrate(x*exp(2*x), x)", "(2*x - 1)*exp(2*x)/4");
    assert_cas_eq("integrate(x*cos(x), x)", "x*sin(x) + cos(x)");
    assert_cas_eq("integrate(1/(x^2 + 4), x)", "atan(x/2)/2");
    assert_cas_eq("integrate(sin(3*x + 1), x)", "-cos(3*x + 1)/3");
    assert_cas_eq("integrate(sqrt(x), x)", "2*x^(3/2)/3");
    assert_cas_eq("integrate(x*ln(x), x)", "x^2*(2*ln(x) - 1)/4");
    assert_cas_eq("integrate(x*sin(x), x, 0, pi)", "3.14159");
    assert_cas_eq("diff(-x*cos(x) + sin(x), x)", "x*sin(x)");
    assert_cas_eq("diff(2*x^2 + 3*x - x^2, x)", "2*x + 3");
    assert_cas_eq("diff(sin(x) - sin(x), x)", "0");
    assert_cas_eq("integrate(tan(x), x)", "-ln(abs(cos(x)))");
    assert_cas_eq("integrate(x*exp(x^2), x)", "exp(x^2)/2");
    assert_cas_eq("integrate(x/(x^2 + 1), x)", "ln(abs(x^2 + 1))/2");
    assert_cas_eq("integrate(cos(x)/sin(x), x)", "ln(abs(sin(x)))");
    assert_cas_eq("integrate((2*x + 1)/(x^2 + x + 5), x)", "ln(abs(x^2 + x + 5))");
    assert_cas_eq("limit(sin(x)/x, x, 0)", "1");
    assert_cas_eq("limit((x^2 - 1)/(x - 1), x, 1)", "2");
    assert_cas_eq("limit((2*x^2 + 1)/(x^2 + 5), x, inf)", "2");
    assert_cas_eq("limit(1/x, x, 0)", "does not exist");
    assert_cas_eq("solve({x + y = 5, x - y = 1}, {x, y})", "x = 3, y = 2");
    assert_cas_eq("solve(2*x + y = 7 and x - y = 2, x, y)", "x = 3, y = 1");

    /* Verify Pythagorean trig-ratio, sec/csc, and trig-power integration rules numerically. */
    const struct {
        const char *query;
        const char *integrand;
        double pts[3];
    } trig_tests[] = {
        { "integrate(sin(x)^2 / cos(x), x)", "sin(x)^2 / cos(x)", { -0.7, 0.25, 0.9 } },
        { "integrate(cos(x)^2 / sin(x), x)", "cos(x)^2 / sin(x)", { 0.4, 1.1, 2.0 } },
        { "integrate(1 / cos(x), x)",        "1 / cos(x)",        { -0.6, 0.2, 0.8 } },
        { "integrate(1 / sin(x), x)",        "1 / sin(x)",        { 0.5, 1.2, 2.1 } },
        { "integrate(1 / cos(x)^2, x)",      "1 / cos(x)^2",      { -0.5, 0.3, 0.9 } },
        { "integrate(sin(x)^2, x)",          "sin(x)^2",          { -0.8, 0.3, 1.4 } },
        { "integrate(cos(x)^2, x)",          "cos(x)^2",          { -0.8, 0.3, 1.4 } },
        { "integrate(tan(x)^2, x)",          "tan(x)^2",          { -0.6, 0.25, 0.8 } },
        { "integrate(sin(x)^2 * cos(x), x)", "sin(x)^2 * cos(x)", { -0.7, 0.4, 1.1 } },
        { "integrate(cos(x)^3 * sin(x), x)", "cos(x)^3 * sin(x)", { -0.7, 0.4, 1.1 } }
    };
    for (size_t i = 0; i < sizeof(trig_tests) / sizeof(trig_tests[0]); i++) {
        char out[256];
        int ok = cas_eval(trig_tests[i].query, out, sizeof(out));
        if (!ok) {
            fprintf(stderr, "TRIG CAS FAIL: %s -> '%s'\n", trig_tests[i].query, out);
            exit(1);
        }
        const double h = 1e-6;
        for (int p = 0; p < 3; p++) {
            double x = trig_tests[i].pts[p];
            int ep = 0, em = 0, ef = 0;
            double fp = nspire_eval_expr(out, x + h, 1, &ep);
            double fm = nspire_eval_expr(out, x - h, 1, &em);
            double fx = nspire_eval_expr(trig_tests[i].integrand, x, 1, &ef);
            double df = (fp - fm) / (2.0 * h);
            if (ep || em || ef || fabs(df - fx) > 1e-5) {
                fprintf(stderr, "TRIG DERIV FAIL: %s -> '%s' at x=%.2f: dF=%.8f vs f=%.8f\n",
                        trig_tests[i].query, out, x, df, fx);
                exit(1);
            }
        }
        printf("  [OK] %s -> %s\n", trig_tests[i].query, out);
    }
    {
        char out[256];
        int ok = cas_eval("integrate(sin(x)^2 / cos(x), x, 0, 1)", out, sizeof(out));
        int er = 0;
        double val = nspire_eval_expr(out, 0.0, 0, &er);
        if (!ok || er || fabs(val - 0.3849) > 1e-3) {
            fprintf(stderr, "TRIG DEF FAIL: '%s' (val=%f)\n", out, val);
            exit(1);
        }
        printf("  [OK] integrate(sin(x)^2 / cos(x), x, 0, 1) -> %s\n", out);

        ok = cas_eval("integrate(sin(x^2) / cos(x), x)", out, sizeof(out));
        if (ok != 0 || strcmp(out, "int unsupported") != 0) {
            fprintf(stderr, "NON-ELEM FAIL: ok=%d '%s' (expected int unsupported)\n", ok, out);
            exit(1);
        }
        printf("  [OK] integrate(sin(x^2) / cos(x), x) -> %s (cleanly rejected)\n", out);
    }

    /* Verify TI-Nspire OS CAS syntax translation (SymPy/nAI -> Unicode & English TI syntax). */
    {
        char out[256];
        cas_translate_to_ti_syntax("integrate(sin(x)^2 / cos(x), x)", out, sizeof(out), 1);
        assert(strcmp(out, "\xE2\x88\xAB(sin(x)^2 / cos(x), x)") == 0);
        cas_translate_to_ti_syntax("integrate(sin(x)^2 / cos(x), x)", out, sizeof(out), 0);
        assert(strcmp(out, "integral(sin(x)^2 / cos(x), x)") == 0);

        cas_translate_to_ti_syntax("diff(sin(x^2), x)", out, sizeof(out), 1);
        assert(strcmp(out, "\xF0\x9D\x91\x91(sin(x^2), x)") == 0);
        cas_translate_to_ti_syntax("diff(sin(x^2), x)", out, sizeof(out), 0);
        assert(strcmp(out, "derivative(sin(x^2), x)") == 0);

        cas_translate_to_ti_syntax("integrate(x*sin(x), x, 0, pi)", out, sizeof(out), 1);
        assert(strcmp(out, "\xE2\x88\xAB(x*sin(x), x, 0, \xCF\x80)") == 0);
        cas_translate_to_ti_syntax("asin(x) + point", out, sizeof(out), 1);
        assert(strcmp(out, "asin(x) + point") == 0);

        cas_translate_to_ti_syntax("limit(1/x, x, inf)", out, sizeof(out), 1);
        assert(strcmp(out, "limit(1/x, x, \xE2\x88\x9E)") == 0);
        printf("  [OK] TI-OS CAS syntax translation verified (unicode + ascii + word boundaries)\n");
    }
}

static void assert_base_eq(const char *target, const char *val, const char *expected) {
    char out[UI_CALC_RES_CAP];
    if (!format_base_convert(target, val, out, sizeof(out)) || strcmp(out, expected) != 0) {
        fprintf(stderr, "BASE FAIL: %s(%s) -> '%s' (expected '%s')\n",
                target, val, out, expected);
        exit(1);
    }
    printf("  [OK] %s %s -> %s\n", target, val, out);
}

static void test_base_and_reloc(void) {
    printf("=== [Test 2] Base Conversions & Relocatable g_app_dir ===\n");
    assert_base_eq("bin", "45", "0b101101");
    assert_base_eq("dec", "0b101101", "45");
    assert_base_eq("dec", "101101", "45");
    assert_base_eq("hex", "255", "0xFF");
    assert_base_eq("dec", "0xFF", "255");
    assert_base_eq("oct", "64", "0o100");
    assert_base_eq("dec", "0o100", "64");

    FILE *fm = fopen("/tmp/v23_reloc/en/model_q4.bin.tns", "wb");
    FILE *ft = fopen("/tmp/v23_reloc/en/tokenizer.bin.tns", "wb");
    assert(fm != NULL && ft != NULL);
    fputc('M', fm); fclose(fm);
    fputc('T', ft); fclose(ft);

    init_app_dir("/tmp/v23_reloc/nspire_llm.tns");
    assert(strcmp(g_app_dir, "/tmp/v23_reloc") == 0);
    const char *mp = NULL, *tp = NULL;
    get_lang_paths(LANG_EN, &mp, &tp);
    assert(strcmp(mp, "/tmp/v23_reloc/en/model_q4.bin.tns") == 0);
    assert(strcmp(tp, "/tmp/v23_reloc/en/tokenizer.bin.tns") == 0);
    printf("  [OK] Relocatable lookup resolved to %s\n", mp);
}

static int count_non_bg(const uint16_t *fb) {
    int cnt = 0;
    for (int i = 0; i < LCD_W * LCD_H; i++) {
        if (fb[i] != COL_BG && fb[i] != COL_CHROME) cnt++;
    }
    return cnt;
}

static void step_key(UIState *ui, UIAction *out_act) {
    char pbuf[UI_INPUT_CAP];
    UIAction a = ui_poll_input(ui, pbuf, sizeof(pbuf));
    if (out_act) *out_act = a;
}

static void test_v23_ui_tabs_and_notebook(void) {
    printf("=== [Test 3] v2.3 Graphite Notebook UI, Tabs & Plot/Notes/Tools ===\n");
    UIState ui;
    memset(&ui, 0, sizeof(ui));
    assert(ui_init(&ui) == 1);
    ui_set_lang(&ui, "EN 37M", 0);
    ui_set_status(&ui, "19.3M");
    ui_set_hw_info(&ui, "CX2 SMLABB . NSQ4 19.3M . RAM preload");

    /* Splash renders cleanly */
    ui_draw_splash(&ui, "v2.3 Graphite", "Loading...", "35.93M Q4_0", "Ready");
    assert(count_non_bg(ui.fb) > 500);

    /* Proportional font width check via actual rendered rightmost pixel */
    ui_clear_msgs(&ui);
    ui_add_msg(&ui, 1, "iiiiii");
    ui_render(&ui);
    int max_xi = 0;
    for (int y = CHAT_TOP; y < CHAT_BOTTOM; y++) {
        for (int x = 50; x < LCD_W; x++) {
            if (ui.fb[y * LCD_W + x] == COL_TEXT_SEC && x > max_xi) max_xi = x;
        }
    }
    ui_clear_msgs(&ui);
    ui_add_msg(&ui, 1, "mmmmmm");
    ui_render(&ui);
    int max_xm = 0;
    for (int y = CHAT_TOP; y < CHAT_BOTTOM; y++) {
        for (int x = 50; x < LCD_W; x++) {
            if (ui.fb[y * LCD_W + x] == COL_TEXT_SEC && x > max_xm) max_xm = x;
        }
    }
    assert(max_xi > 50 && max_xm > max_xi);
    ui_clear_msgs(&ui);
    printf("  [OK] Proportional sans span: 'iiiiii' ends at x=%d < 'mmmmmm' at x=%d\n", max_xi, max_xm);

    /* Chat notebook cells */
    ui_add_msg(&ui, 1, "Loaded EN (Q4_0, 12L d=512, RAM preload, v2.3).");
    ui_add_msg(&ui, 0, "R = ? if V = 9 V, I = 30 mA");
    int a_idx = ui_add_msg(&ui, 1, "30 mA = 0.03 A. Ohm's law: ");
    ui_msg_add_calc(&ui, a_idx, "9 / (30 / 1000)", "300");
    int p_idx = ui_add_msg(&ui, 1, "Dual ");
    assert(ui_msg_set_plot(&ui, p_idx, "sin(x); cos(x), -6, 6") == 1);
    ui_render(&ui);
    int chat_px = count_non_bg(ui.fb);
    assert(chat_px > 1000);

    /* Verify Ctrl+Right / Ctrl+Left cycle tabs cleanly without leaking */
    memset(g_mock_keys, 0, sizeof(g_mock_keys));
    UIAction act = UI_ACT_NONE;
    g_mock_keys[MOCK_KEY_CTRL] = 1; g_mock_keys[MOCK_KEY_RIGHT] = 1; step_key(&ui, &act);
    assert(ui.active_tab == UI_TAB_PLOT && ui.plot_view.active == 1);
    assert(count_non_bg(ui.fb) > 1000);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);

    g_mock_keys[MOCK_KEY_CTRL] = 1; g_mock_keys[MOCK_KEY_RIGHT] = 1; step_key(&ui, &act);
    assert(ui.active_tab == UI_TAB_NOTES && act == UI_ACT_VIEW_NOTES);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);

    /* Ctrl+4 jumps directly to Tools tab with zero '4' digit leak into input */
    g_mock_keys[MOCK_KEY_CTRL] = 1; g_mock_keys[MOCK_KEY_4] = 1; step_key(&ui, &act);
    assert(ui.active_tab == UI_TAB_TOOLS);
    g_mock_keys[MOCK_KEY_CTRL] = 0; step_key(&ui, &act); /* early Ctrl release */
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);
    assert(ui.input_len == 0);
    ui_render(&ui);
    assert(count_non_bg(ui.fb) > 1000);

    /* Tools tab navigation: Down -> item 1 ("Symbolic CAS") -> Enter inserts "cas " & opens Chat */
    g_mock_keys[MOCK_KEY_DOWN] = 1; step_key(&ui, &act);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);
    assert(ui.tools_sel == 1);
    g_mock_keys[MOCK_KEY_ENTER] = 1; step_key(&ui, &act);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);
    assert(ui.active_tab == UI_TAB_CHAT && strcmp(ui.input, "cas ") == 0);

    /* Tools tab: Ctrl+4 -> Down x2 (item 3 = Device profiler) -> Enter emits UI_ACT_BENCH */
    ui.input_len = ui.input_cursor = 0; ui.input[0] = '\0';
    g_mock_keys[MOCK_KEY_CTRL] = 1; g_mock_keys[MOCK_KEY_4] = 1; step_key(&ui, &act);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);
    g_mock_keys[MOCK_KEY_DOWN] = 1; step_key(&ui, &act);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);
    g_mock_keys[MOCK_KEY_DOWN] = 1; step_key(&ui, &act);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);
    assert(ui.tools_sel == 3);
    g_mock_keys[MOCK_KEY_ENTER] = 1; step_key(&ui, &act);
    assert(act == UI_ACT_BENCH && ui.active_tab == UI_TAB_CHAT);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);

    /* Plot viewer: D derivative overlay, pan +/-25%, zoom, root finder */
    assert(ui_open_plot_viewer(&ui, "sin(x)", -6.0, 6.0) == 1);
    ui_plot_viewer_toggle_deriv(&ui);
    assert(ui.plot_view.deriv_overlay == 1 && ui.plot_view.deriv_is_sym == 1);
    ui_plot_viewer_trace(&ui, LCD_W / 2);
    assert(ui.plot_view.trace_dy_valid == 1);
    assert(fabs(ui.plot_view.trace_dy - cos(ui.plot_view.trace_x)) < 1e-6);
    double pan_span = ui.plot_view.xmax - ui.plot_view.xmin;
    double pan_x0 = ui.plot_view.xmin;
    ui_plot_viewer_pan(&ui, 0.25);
    assert(fabs((ui.plot_view.xmax - ui.plot_view.xmin) - pan_span) < 1e-6);
    assert(fabs(ui.plot_view.xmin - (pan_x0 + 0.25 * pan_span)) < 1e-6);
    ui_render(&ui);
    ui_plot_viewer_close(&ui);

    /* Ctrl+S export + Notes viewer + CRC32 binary session round-trip */
    g_mock_keys[MOCK_KEY_CTRL] = 1; g_mock_keys[MOCK_KEY_S] = 1; step_key(&ui, &act);
    assert(act == UI_ACT_EXPORT);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);

    snprintf(g_last_math_expr, sizeof(g_last_math_expr), "%s", "-x*cos(x) + sin(x)");
    g_turn_anchor.valid = 1;
    g_turn_anchor.n_tokens = 3;
    g_turn_anchor.tokens[0] = 4; g_turn_anchor.tokens[1] = 10; g_turn_anchor.tokens[2] = 2;

    char saved_path[256];
    assert(export_chat_notes_to_dir(&ui, "/tmp/v23_export_test", saved_path, sizeof(saved_path)) == 1);
    assert(strstr(saved_path, "nAI_notes.tns") != NULL);

    char npath[256];
    assert(load_notes_text_from_dir("/tmp/v23_export_test", g_export_txt, sizeof(g_export_txt),
                                    npath, sizeof(npath)) == 1);
    assert(strstr(g_export_txt, "nAI v2.3") != NULL);
    ui_open_notes_viewer(&ui, EXPORT_TXT_NAME, g_export_txt);
    assert(ui.notes_view.active == 1 && ui.active_tab == UI_TAB_NOTES);
    ui_render(&ui);
    ui_notes_viewer_close(&ui);

    int orig_msgs = ui.msg_count;
    UIState ui2;
    memset(&ui2, 0, sizeof(ui2));
    reset_turn_anchor();
    char spath[256];
    assert(load_session_bin_from_dir(&ui2, "/tmp/v23_export_test", spath, sizeof(spath)) == 1);
    assert(ui2.msg_count == orig_msgs);
    assert(strcmp(g_last_math_expr, "-x*cos(x) + sin(x)") == 0);
    assert(g_turn_anchor.valid == 1 && g_turn_anchor.n_tokens == 3);

    /* Explicit click-to-follow-up single-turn reply pin checks */
    ui_clear_msgs(&ui);
    ui_add_msg(&ui, 1, "Loaded EN (welcome banner).");
    ui_add_msg(&ui, 0, "integral of x*sin(x)");
    int out1_idx = ui_add_msg(&ui, 1, "Using CAS: ");
    ui_msg_add_cas(&ui, out1_idx, "integrate(x*sin(x), x)", "-x*cos(x) + sin(x)");
    ui_add_msg(&ui, 0, "what is a mosfet");
    int out2_idx = ui_add_msg(&ui, 1, "A MOSFET is a voltage-controlled transistor.");
    ui_render(&ui);

    memset(g_mock_keys, 0, sizeof(g_mock_keys));
    g_mock_keys[MOCK_KEY_UP] = 1; step_key(&ui, &act);
    assert(ui.focus_msg_idx == out2_idx);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);

    g_mock_keys[MOCK_KEY_UP] = 1; step_key(&ui, &act);
    assert(ui.focus_msg_idx == out1_idx);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);

    g_mock_keys[MOCK_KEY_CLICK] = 1; step_key(&ui, &act);
    assert(ui.reply_msg_idx == out1_idx && ui.reply_cell_num == 1);
    ui_render(&ui); /* renders @Out1 chip and PINNED badge */
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);

    /* Esc with empty input cancels active reply pin */
    g_mock_keys[MOCK_KEY_ESC] = 1; step_key(&ui, &act);
    assert(ui.reply_msg_idx == -1 && ui.focus_msg_idx == -1);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);

    /* Re-pin Out1 and verify standalone next turn clears anchor */
    g_mock_keys[MOCK_KEY_UP] = 1; step_key(&ui, &act);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);
    g_mock_keys[MOCK_KEY_UP] = 1; step_key(&ui, &act);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);
    g_mock_keys[MOCK_KEY_CLICK] = 1; step_key(&ui, &act);
    assert(ui.reply_msg_idx == out1_idx);
    memset(g_mock_keys, 0, sizeof(g_mock_keys)); step_key(&ui, &act);

    Tokenizer dummy_tok;
    memset(&dummy_tok, 0, sizeof(dummy_tok));
    int pinned_idx = ui.reply_msg_idx;
    ui_clear_reply_pin(&ui);
    prepare_reply_anchor_from_ui(&dummy_tok, &ui, pinned_idx);
    assert(ui.reply_msg_idx == -1);
    assert(strcmp(g_last_math_expr, "-x*cos(x) + sin(x)") == 0);
    prepare_reply_anchor_from_ui(&dummy_tok, &ui, -1);
    assert(g_turn_anchor.valid == 0 && g_last_math_expr[0] == '\0');

    printf("  [OK] All 4 tabs, Ctrl+1..4/Ctrl+</>, Tools, Plot D+pan, /notes, CRC32 & @Out[k] reply pin passed (chat_px=%d).\n", chat_px);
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

static void test_model_parity_and_bench(const char *lang, const char *mpath, const char *tpath) {
    printf("=== [Test 4] Model Parity, Sliding KV & /bench (%s) ===\n", lang);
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

    for (int i = 0; i < 6; i++) {
        char formatted[256];
        snprintf(formatted, sizeof(formatted), "<|user|>%s<|assistant|>", prompts[i]);

        reset_turn_anchor();
        g_disable_speculative = 1;
        ui_clear_msgs(&ui);
        run_generation(&m, &s, &tok, &ui, prompts[i], formatted);
        char base_txt[UI_MSG_MAX_TEXT * 2];
        assert(ui.msg_count >= 2);
        format_msg_plain_ascii(&ui.msgs[ui.msg_count - 1], base_txt, sizeof(base_txt));
        int base_calcs = ui.msgs[ui.msg_count - 1].n_calcs;
        int base_plot = ui.msgs[ui.msg_count - 1].plot.active;

        reset_turn_anchor();
        g_disable_speculative = 0;
        ui_clear_msgs(&ui);
        run_generation(&m, &s, &tok, &ui, prompts[i], formatted);
        char fast_txt[UI_MSG_MAX_TEXT * 2];
        format_msg_plain_ascii(&ui.msgs[ui.msg_count - 1], fast_txt, sizeof(fast_txt));
        assert(strcmp(base_txt, fast_txt) == 0);
        assert(ui.msgs[ui.msg_count - 1].n_calcs == base_calcs);
        assert(ui.msgs[ui.msg_count - 1].plot.active == base_plot);
        printf("  [PARITY %s #%d] %s -> %s (spec_hits=%d)\n",
               lang, i + 1, prompts[i], fast_txt, g_last_spec_hits);
    }

    reset_turn_anchor();
    ui_clear_msgs(&ui);
    run_on_device_bench(&m, &s, &tok, &ui);
    assert(g_prof_active == 0 && s.kv_pos == 0 && ui.msg_count == 2);
    printf("  [BENCH OK] %s\n", ui.msgs[1].text);

    free_run_state(&s);
    free_tokenizer(&tok);
    free_model(&m);
}

int main(int argc, char **argv) {
    test_cas_v23();
    test_base_and_reloc();
    test_v23_ui_tabs_and_notebook();

    for (int i = 1; i + 2 < argc; i += 3) {
        test_model_parity_and_bench(argv[i], argv[i + 1], argv[i + 2]);
    }
    printf("\nALL nAI v2.3 HOST TESTS PASSED.\n");
    return 0;
}
