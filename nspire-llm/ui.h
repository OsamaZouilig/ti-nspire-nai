#ifndef NSPIRE_LLM_UI_H
#define NSPIRE_LLM_UI_H

#include <stddef.h>
#include <stdint.h>

/* =========================================================================
 * nAI v2.3 — Native TI-Nspire 320x240 RGB565 Notebook UI Specification
 * Adapted from heydamir/unslop (CC BY 4.0) — Graphite + Instrument Teal
 * ========================================================================= */

#define LCD_W            320
#define LCD_H            240
#define HEADER_H         24
#define INPUT_H          24
#define CHAT_TOP         24
#define CHAT_BOTTOM      216
#define BUBBLE_RADIUS    3
#define BUBBLE_PAD_X     6
#define BUBBLE_PAD_Y     4
#define FONT_CELL_W      6  /* 5x7 monospace cell for math/meta/keycaps */
#define FONT_LINE_H      10
#define LAYOUT_STAGGERED 0  /* 0=full-width notebook flow */

/* Approved Palette: Graphite + Instrument Teal (RGB565) */
#define COL_CHROME          0x0862
#define COL_BG              0x10A2
#define COL_CARD            0x18C3
#define COL_RAISED          0x2104
#define COL_HAIRLINE        0x2125
#define COL_TEXT            0xEF7D
#define COL_TEXT_SEC        0xA514
#define COL_TEXT_MUTED      0x8431
#define COL_ACCENT          0x2EB7
#define COL_ACCENT_BG       0x1124
#define COL_OK              0x4E11

/* Semantic Aliases */
#define COL_HEADER_BG       COL_CHROME
#define COL_HEADER_BORDER   COL_HAIRLINE
#define COL_HEADER_TEXT     COL_TEXT
#define COL_BADGE_BG        COL_RAISED
#define COL_BADGE_TEXT      COL_TEXT_MUTED
#define COL_USER_BG         COL_CARD
#define COL_USER_BORDER     COL_HAIRLINE
#define COL_USER_TEXT       COL_TEXT
#define COL_AI_BG           COL_BG
#define COL_AI_BORDER       COL_HAIRLINE
#define COL_AI_TEXT         COL_TEXT_SEC
#define COL_PILL_BG         COL_RAISED
#define COL_PILL_BORDER     COL_HAIRLINE
#define COL_PILL_TEXT       COL_TEXT
#define COL_CAS_PILL_BG     COL_ACCENT_BG
#define COL_CAS_PILL_BORDER COL_ACCENT
#define COL_CAS_PILL_TEXT   COL_ACCENT
#define COL_PLOT_GRID       0x18E4
#define COL_PLOT_AXIS       0x31A7
#define COL_PLOT_CURVE      COL_ACCENT
#define COL_PLOT_CURVE2     COL_TEXT_SEC
#define COL_DRAWER_BG       COL_CARD
#define COL_DRAWER_BORDER   COL_HAIRLINE
#define COL_DRAWER_TEXT     COL_TEXT_MUTED
#define COL_INPUT_BG        COL_CHROME
#define COL_CURSOR          COL_ACCENT

/* =========================================================================
 * Chat State & Inline <calc> Pill Markers
 * ========================================================================= */

#define UI_MAX_MSGS           16
#define UI_MSG_MAX_TEXT       512
#define UI_MAX_CALCS_PER_MSG  4
#define UI_CALC_EXPR_CAP      96
#define UI_CALC_RES_CAP       96
#define UI_INPUT_CAP          192
#define UI_PLOT_W             150
#define UI_PLOT_H             76

/*
 * Control bytes 0x01..0x04 embedded in UIMsg.text mark inline "[ result > ]"
 * pills referencing calcs[0..3]; 0x05 marks an in-progress "[ ... ]" pill.
 */
#define UI_CALC_MARKER_BASE    0x01
#define UI_CALC_PENDING_MARKER 0x05

/*
 * Custom 5x7 TI-Nspire math & French accent glyphs stored as single bytes
 * 0x80..0x99 (disjoint from ASCII 0x20..0x7E and UTF-8 lead bytes 0xC2..0xF4).
 */
#define UI_GLYPH_FIRST 0x80
#define UI_GLYPH_SQRT  0x80
#define UI_GLYPH_PI    0x81
#define UI_GLYPH_OHM   0x82
#define UI_GLYPH_DEG   0x83
#define UI_GLYPH_THETA 0x84
#define UI_GLYPH_TIMES 0x85
#define UI_GLYPH_DIV   0x86
#define UI_GLYPH_PM    0x87
#define UI_GLYPH_LE    0x88
#define UI_GLYPH_GE    0x89
#define UI_GLYPH_NE    0x8A
#define UI_GLYPH_INF   0x8B
#define UI_GLYPH_SUP2  0x8C
#define UI_GLYPH_SUP3  0x8D
#define UI_GLYPH_DOT   0x8E
#define UI_GLYPH_ARROW 0x8F
#define UI_GLYPH_EA    0x90
#define UI_GLYPH_EG    0x91
#define UI_GLYPH_EC    0x92
#define UI_GLYPH_AG    0x93
#define UI_GLYPH_AC    0x94
#define UI_GLYPH_CC    0x95
#define UI_GLYPH_UG    0x96
#define UI_GLYPH_UC    0x97
#define UI_GLYPH_IC    0x98
#define UI_GLYPH_OC    0x99
#define UI_GLYPH_LAST  0x99

/* Single <calc> or <cas> result pill and drawer record attached to a UIMsg. */
typedef struct {
    char expr[UI_CALC_EXPR_CAP];
    char result[UI_CALC_RES_CAP];
    int  is_cas; /* 0 = C numerical calc pill, 1 = cyan CAS symbolic pill */
} UICalcEntry;

/* Sampled 150x76 curve payload rendered inside an AI bubble for <plot>expr[; expr2]</plot>. */
typedef struct {
    int    active;
    char   expr[72];
    int    has_expr2;
    char   expr2[72];
    double xmin;
    double xmax;
    double ymin;
    double ymax;
    int8_t py[UI_PLOT_W];  /* -1 when invalid/asymptote, else [0..UI_PLOT_H-1] */
    int8_t py2[UI_PLOT_W]; /* optional 2nd curve (amber COL_PLOT_CURVE2) */
} UIPlotEntry;

/* Single user or assistant chat bubble with inline calc/CAS pills and optional plot. */
typedef struct {
    int         is_ai;
    char        text[UI_MSG_MAX_TEXT];
    int         text_len;
    UICalcEntry calcs[UI_MAX_CALCS_PER_MSG];
    int         n_calcs;
    int         calc_pending;
    UIPlotEntry plot;
    uint8_t     utf8_buf[4];
    int         utf8_len;
} UIMsg;

/* Persistent top-level workspace tabs (Chat | Plot | Notes | Tools). */
typedef enum {
    UI_TAB_CHAT  = 0,
    UI_TAB_PLOT  = 1,
    UI_TAB_NOTES = 2,
    UI_TAB_TOOLS = 3
} UITab;

/* High-level user actions returned by ui_poll_input() and menu selection. */
typedef enum {
    UI_ACT_NONE = 0,
    UI_ACT_SUBMIT = 1,
    UI_ACT_SWITCH_LANG = 2,
    UI_ACT_CLEAR = 3,
    UI_ACT_DEMO = 4,
    UI_ACT_QUIT = 5,
    UI_ACT_EXPORT = 6,
    UI_ACT_VIEW_NOTES = 7,
    UI_ACT_LOAD_SESSION = 8,
    UI_ACT_BENCH = 9
} UIAction;

/* Full-screen interactive 320x240 <plot> viewer with trace cursor, pan, zoom & f'(x) overlay. */
typedef struct {
    int    active;
    char   expr[72];
    int    has_expr2;
    char   expr2[72];
    int    deriv_overlay;
    char   deriv_expr[72];
    int    deriv_is_sym;
    double xmin;
    double xmax;
    double ymin;
    double ymax;
    int    cursor_px;
    int    show_grid;
    int    coord_mode;
    double trace_x;
    double trace_y;
    int    trace_valid;
    double trace_y2;
    int    trace_y2_valid;
    double trace_dy;
    int    trace_dy_valid;
    int    near_root;
    double root_x;
} UIPlotViewer;

/* Full-screen scrollable 320x240 plain-text viewer for saved nAI_notes.txt.tns. */
typedef struct {
    int         active;
    const char *text;        /* points to static buffer in main.c (zero extra RAM) */
    char        title[48];
    int         scroll_line;
    int         total_lines;
} UINotesViewer;

/* Scratchpad-style popup grid overlays triggered by trig, pi, Ctrl+=, or Book/Catalog. */
typedef enum {
    UI_POPUP_NONE  = 0,
    UI_POPUP_TRIG  = 1, /* 2x3: sin(, cos(, tan(, asin(, acos(, atan( */
    UI_POPUP_CONST = 2, /* 3x3: pi, e, i, inf, theta, deg, ohm, sqrt(, +- */
    UI_POPUP_CAS   = 3, /* 3x3: ()/(), sqrt(, ^2, ^3, ln(, log(, solve(, diff(, integrate( */
    UI_POPUP_INEQ  = 4  /* 2x3: !=, <=, >=, <, >, = */
} UIPopupMode;

/* Complete framebuffer, scrollable chat history, modal menu, and input state. */
typedef struct {
    uint16_t fb[LCD_W * LCD_H];
    UIMsg    msgs[UI_MAX_MSGS];
    int      msg_count;
    int      scroll_y;
    int      max_scroll;
    int      auto_scroll;
    int      show_calc_drawer;
    int      menu_open;
    int      menu_sel;
    int      popup_mode;
    int      popup_sel;
    int      generating;
    int      is_fr;
    char     lang_badge[16];
    char     status_text[32];
    char     input[UI_INPUT_CAP];
    int      input_len;
    int      input_cursor;
    int      shift_held;
    int      ctrl_held;
    int          last_gen_tokens;
    uint32_t     last_gen_ms;
    uint32_t     frame_count;
    int      active_tab;
    int      tools_sel;
    char     hw_info[64];
    UIPlotViewer  plot_view;
    UINotesViewer notes_view;
    char          toast_text[96];
    int           toast_frames;
    int           focus_msg_idx;
    int           reply_msg_idx;
    int           reply_cell_num;
} UIState;

/* Initialize RGB565 framebuffer state and switch LCD hardware via libndls. */
int  ui_init(UIState *ui);
/* Restore TI-Nspire OS LCD mode before exiting. */
void ui_shutdown(UIState *ui);
/* Render a full-screen centered loading or error splash card immediately. */
void ui_draw_splash(UIState *ui, const char *title,
                    const char *line1, const char *line2, const char *line3);

/* Set top-bar language/model tier badge (e.g., "EN 37M") and menu language flag. */
void ui_set_lang(UIState *ui, const char *badge, int is_fr);
/* Update right-aligned top-bar status readout (e.g., "19.3M" or "1.60 tok/s"). */
void ui_set_status(UIState *ui, const char *status);
/* Set compact hardware status string shown at the bottom of the Tools tab. */
void ui_set_hw_info(UIState *ui, const char *info);
/* Switch active workspace tab (`UI_TAB_*`), syncing plot/notes view state. */
void ui_set_tab(UIState *ui, UITab tab, UIAction *out_act);
/* Clear all chat bubbles and reset scroll offset to top. */
void ui_clear_msgs(UIState *ui);
/* Clear any active reply focus/pin so the next submission is a fresh standalone turn. */
void ui_clear_reply_pin(UIState *ui);
/* Append a new user (is_ai=0) or assistant (is_ai=1) bubble, evicting oldest if full. */
int  ui_add_msg(UIState *ui, int is_ai, const char *text);
/* Append printable ASCII / UTF-8 glyphs onto message `idx`. */
void ui_msg_append_text(UIState *ui, int idx, const char *piece);
/* Convert ASCII math/units (`sqrt(`, `pi`, ` ohm`, ` deg`, `^2`, `<=`, etc.) into TI glyphs. */
void ui_pretty_print_math(const char *src, char *dst, size_t cap);
/* Normalize TI math/accent glyphs (0x80..0x99 or UTF-8) back into strict ASCII for CAS/LLM. */
void ui_normalize_to_ascii(const char *src, char *dst, size_t cap);
/* Show or hide the in-progress "[ ... ]" inline calculation pill on message `idx`. */
void ui_msg_set_calc_pending(UIState *ui, int idx, int pending);
/* Bind a resolved C calculation pill `[ result > ]` + drawer entry to message `idx`. */
void ui_msg_add_calc(UIState *ui, int idx, const char *expr, const char *result);
/* Bind a resolved TI-Nspire CAS pill (cyan) + `CAS:` drawer entry to message `idx`. */
void ui_msg_add_cas(UIState *ui, int idx, const char *expr, const char *result);
/* Return 1 if `spec` (`"expr"` or `"expr, xmin, xmax"`) is valid and yields >= 2 finite points. */
int  ui_can_plot(const char *spec);
/* Sample and attach an inline `<plot>` graph (`"expr"` or `"expr, xmin, xmax"`). Returns 1 on success. */
int  ui_msg_set_plot(UIState *ui, int idx, const char *spec);
/* Open full-screen interactive 320x240 plot viewer (supports optional 2nd curve). */
int  ui_open_plot_viewer(UIState *ui, const char *expr, double xmin, double xmax);
int  ui_open_plot_viewer2(UIState *ui, const char *expr1, const char *expr2,
                          double xmin, double xmax);
/* Move full-screen plot trace cursor to pixel X (`0..LCD_W-1`) and evaluate (x, y). */
void ui_plot_viewer_trace(UIState *ui, int cursor_px);
/* Zoom full-screen plot around trace cursor (`factor < 1` zooms in, `> 1` zooms out). */
void ui_plot_viewer_zoom(UIState *ui, double factor);
/* Pan full-screen plot X viewport by `frac * (xmax - xmin)` without changing zoom. */
void ui_plot_viewer_pan(UIState *ui, double frac);
/* Toggle live derivative overlay `y' = f'(x)` (symbolic CAS diff with numeric fallback). */
void ui_plot_viewer_toggle_deriv(UIState *ui);
/* Close the full-screen plot viewer and return to chat view. */
void ui_plot_viewer_close(UIState *ui);
/* Open the most recent `<plot>` bubble currently visible (or latest in chat). */
int  ui_open_latest_plot(UIState *ui);
/* Open full-screen scrollable Notes reader referencing a static text buffer. */
void ui_open_notes_viewer(UIState *ui, const char *title, const char *text);
/* Scroll full-screen Notes reader by `delta_lines` (negative=up, positive=down). */
void ui_notes_viewer_scroll(UIState *ui, int delta_lines);
/* Close full-screen Notes reader and return to chat view. */
void ui_notes_viewer_close(UIState *ui);
/* Display a brief confirmation toast banner above the input bar. */
void ui_show_toast(UIState *ui, const char *msg);

/* Insert `text` at current input cursor; place cursor at `cursor_offset` (or end if < 0). */
void     ui_insert_text(UIState *ui, const char *text, int cursor_offset);
/* Apply STEM quick-insert menu item `idx` to input buffer or output action. */
void     ui_select_menu_item(UIState *ui, int idx, UIAction *out_act);
/* Open or close a Scratchpad-style popup grid (`UI_POPUP_*`), resetting highlight. */
void     ui_open_popup(UIState *ui, UIPopupMode mode);
/* Move popup selection cursor by `(dx, dy)` across the 2D grid with wrap-around. */
void     ui_popup_move(UIState *ui, int dx, int dy);
/* Insert the currently highlighted popup entry at `input_cursor` and close the popup. */
void     ui_popup_confirm(UIState *ui);

/* Compose chat bubbles, header, input bar, and optional menu overlay, then blit LCD. */
void     ui_render(UIState *ui);
/* Poll keypad once (~15 ms frame tick), edit input buffer, and return edge-triggered UIAction. */
UIAction ui_poll_input(UIState *ui, char *out_prompt, size_t out_cap);
/* Non-blocking check during generation: returns 1 on ESC abort, handles VAR/scroll. */
int      ui_check_gen_keys(UIState *ui);
/* Block until keypad is released, pressed once, and released again. */
void     ui_wait_any_key(void);

#endif /* NSPIRE_LLM_UI_H */
