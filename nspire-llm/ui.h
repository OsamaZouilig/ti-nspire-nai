#ifndef NSPIRE_LLM_UI_H
#define NSPIRE_LLM_UI_H

#include <stddef.h>
#include <stdint.h>

/* =========================================================================
 * nAI v1.3 — Native TI-Nspire 320x240 RGB565 Framebuffer UI Specification
 * ========================================================================= */

#define LCD_W            320
#define LCD_H            240
#define HEADER_H         20
#define INPUT_H          24
#define CHAT_TOP         20
#define CHAT_BOTTOM      216
#define BUBBLE_RADIUS    4
#define BUBBLE_PAD_X     6
#define BUBBLE_PAD_Y     5
#define FONT_CELL_W      6  /* 5x7 bitmap glyph */
#define FONT_LINE_H      10
#define LAYOUT_STAGGERED 1  /* 1=staggered (78%/90%), 0=full-width */

/* Active Theme: Dark Slate (RGB565) */
#define COL_BG            0x0882
#define COL_HEADER_BG     0x10C4
#define COL_HEADER_BORDER 0x31A7
#define COL_HEADER_TEXT   0xF7BF
#define COL_BADGE_BG      0x1B7D
#define COL_USER_BG       0x19CB
#define COL_USER_BORDER   0x3C5F
#define COL_USER_TEXT     0xF7BF
#define COL_AI_BG         0x10C4
#define COL_AI_BORDER     0x31A7
#define COL_AI_TEXT       0xE77E
#define COL_PILL_BG       0x3940
#define COL_PILL_BORDER   0xD4C4
#define COL_PILL_TEXT     0xFEEF
#define COL_DRAWER_BG     0x0862
#define COL_DRAWER_BORDER 0x49C2
#define COL_DRAWER_TEXT   0xE588
#define COL_INPUT_BG      0x10C4
#define COL_CURSOR        0x5D3F

/* =========================================================================
 * Chat State & Inline <calc> Pill Markers
 * ========================================================================= */

#define UI_MAX_MSGS           16
#define UI_MSG_MAX_TEXT       512
#define UI_MAX_CALCS_PER_MSG  4
#define UI_CALC_EXPR_CAP      72
#define UI_CALC_RES_CAP       32
#define UI_INPUT_CAP          192

/*
 * Control bytes 0x01..0x04 embedded in UIMsg.text mark inline "[ result > ]"
 * pills referencing calcs[0..3]; 0x05 marks an in-progress "[ ... ]" pill.
 */
#define UI_CALC_MARKER_BASE    0x01
#define UI_CALC_PENDING_MARKER 0x05

typedef struct {
    char expr[UI_CALC_EXPR_CAP];
    char result[UI_CALC_RES_CAP];
} UICalcEntry;

typedef struct {
    int         is_ai;
    char        text[UI_MSG_MAX_TEXT];
    int         text_len;
    UICalcEntry calcs[UI_MAX_CALCS_PER_MSG];
    int         n_calcs;
    int         calc_pending;
} UIMsg;

typedef enum {
    UI_ACT_NONE = 0,
    UI_ACT_SUBMIT = 1,
    UI_ACT_SWITCH_LANG = 2,
    UI_ACT_CLEAR = 3,
    UI_ACT_DEMO = 4,
    UI_ACT_QUIT = 5
} UIAction;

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
    int      generating;
    int      is_fr;
    char     lang_badge[16];
    char     status_text[32];
    char     input[UI_INPUT_CAP];
    int      input_len;
    int      input_cursor;
    int      shift_held;
    int      ctrl_held;
    int      last_gen_tokens;
    uint32_t last_gen_ms;
    uint32_t frame_count;
} UIState;

/* Lifecycle & Splash */
int  ui_init(UIState *ui);
void ui_shutdown(UIState *ui);
void ui_draw_splash(UIState *ui, const char *title,
                    const char *line1, const char *line2, const char *line3);

/* State Updates */
void ui_set_lang(UIState *ui, const char *badge, int is_fr);
void ui_set_status(UIState *ui, const char *status);
void ui_clear_msgs(UIState *ui);
int  ui_add_msg(UIState *ui, int is_ai, const char *text);
void ui_msg_append_text(UIState *ui, int idx, const char *piece);
void ui_msg_set_calc_pending(UIState *ui, int idx, int pending);
void ui_msg_add_calc(UIState *ui, int idx, const char *expr, const char *result);

void     ui_insert_text(UIState *ui, const char *text, int cursor_offset);
void     ui_select_menu_item(UIState *ui, int idx, UIAction *out_act);

/* Framebuffer Render & Keypad Input */
void     ui_render(UIState *ui);
UIAction ui_poll_input(UIState *ui, char *out_prompt, size_t out_cap);
int      ui_check_gen_keys(UIState *ui);
void     ui_wait_any_key(void);

#endif /* NSPIRE_LLM_UI_H */
