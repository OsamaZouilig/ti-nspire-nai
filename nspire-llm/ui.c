/*
 * nAI v2.1 — Native TI-Nspire 320x240 RGB565 Framebuffer Chat UI
 *
 * Renders via libndls lcd_init(SCR_320x240_565) + lcd_blit(fb, SCR_320x240_565).
 * Features:
 *   - Dark Slate RGB565 theme with scanline-stepped rounded bubbles (r=4px)
 *   - Inline clickable/toggleable <calc> result pills: [ result > ]
 *   - KEY_NSPIRE_VAR toggles inset calculation drawer: "C: expr = result"
 *   - KEY_NSPIRE_MENU opens STEM quick-insert modal overlay w/ smart cursor
 *   - KEY_NSPIRE_TAB switches EN/FR, KEY_NSPIRE_DOC clears chat, ESC aborts
 */

#include "ui.h"
#include "cas_bridge.h"

#include <libndls.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* =========================================================================
 * 5x7 ASCII Bitmap Font (0x20..0x7E, column-major, bit 0 = top row)
 * ========================================================================= */

static const uint8_t FONT5X7[95][5] = {
    {0x00, 0x00, 0x00, 0x00, 0x00}, /* ' ' */
    {0x00, 0x00, 0x5F, 0x00, 0x00}, /* '!' */
    {0x00, 0x07, 0x00, 0x07, 0x00}, /* '"' */
    {0x14, 0x7F, 0x14, 0x7F, 0x14}, /* '#' */
    {0x24, 0x2A, 0x7F, 0x2A, 0x12}, /* '$' */
    {0x23, 0x13, 0x08, 0x64, 0x62}, /* '%' */
    {0x36, 0x49, 0x55, 0x22, 0x50}, /* '&' */
    {0x00, 0x05, 0x03, 0x00, 0x00}, /* '\'' */
    {0x00, 0x1C, 0x22, 0x41, 0x00}, /* '(' */
    {0x00, 0x41, 0x22, 0x1C, 0x00}, /* ')' */
    {0x14, 0x08, 0x3E, 0x08, 0x14}, /* '*' */
    {0x08, 0x08, 0x3E, 0x08, 0x08}, /* '+' */
    {0x00, 0x50, 0x30, 0x00, 0x00}, /* ',' */
    {0x08, 0x08, 0x08, 0x08, 0x08}, /* '-' */
    {0x00, 0x60, 0x60, 0x00, 0x00}, /* '.' */
    {0x20, 0x10, 0x08, 0x04, 0x02}, /* '/' */
    {0x3E, 0x51, 0x49, 0x45, 0x3E}, /* '0' */
    {0x00, 0x42, 0x7F, 0x40, 0x00}, /* '1' */
    {0x42, 0x61, 0x51, 0x49, 0x46}, /* '2' */
    {0x21, 0x41, 0x45, 0x4B, 0x31}, /* '3' */
    {0x18, 0x14, 0x12, 0x7F, 0x10}, /* '4' */
    {0x27, 0x45, 0x45, 0x45, 0x39}, /* '5' */
    {0x3C, 0x4A, 0x49, 0x49, 0x30}, /* '6' */
    {0x01, 0x71, 0x09, 0x05, 0x03}, /* '7' */
    {0x36, 0x49, 0x49, 0x49, 0x36}, /* '8' */
    {0x06, 0x49, 0x49, 0x29, 0x1E}, /* '9' */
    {0x00, 0x36, 0x36, 0x00, 0x00}, /* ':' */
    {0x00, 0x56, 0x36, 0x00, 0x00}, /* ';' */
    {0x08, 0x14, 0x22, 0x41, 0x00}, /* '<' */
    {0x14, 0x14, 0x14, 0x14, 0x14}, /* '=' */
    {0x00, 0x41, 0x22, 0x14, 0x08}, /* '>' */
    {0x02, 0x01, 0x51, 0x09, 0x06}, /* '?' */
    {0x32, 0x49, 0x79, 0x41, 0x3E}, /* '@' */
    {0x7E, 0x11, 0x11, 0x11, 0x7E}, /* 'A' */
    {0x7F, 0x49, 0x49, 0x49, 0x36}, /* 'B' */
    {0x3E, 0x41, 0x41, 0x41, 0x22}, /* 'C' */
    {0x7F, 0x41, 0x41, 0x22, 0x1C}, /* 'D' */
    {0x7F, 0x49, 0x49, 0x49, 0x41}, /* 'E' */
    {0x7F, 0x09, 0x09, 0x09, 0x01}, /* 'F' */
    {0x3E, 0x41, 0x49, 0x49, 0x7A}, /* 'G' */
    {0x7F, 0x08, 0x08, 0x08, 0x7F}, /* 'H' */
    {0x00, 0x41, 0x7F, 0x41, 0x00}, /* 'I' */
    {0x20, 0x40, 0x41, 0x3F, 0x01}, /* 'J' */
    {0x7F, 0x08, 0x14, 0x22, 0x41}, /* 'K' */
    {0x7F, 0x40, 0x40, 0x40, 0x40}, /* 'L' */
    {0x7F, 0x02, 0x0C, 0x02, 0x7F}, /* 'M' */
    {0x7F, 0x04, 0x08, 0x10, 0x7F}, /* 'N' */
    {0x3E, 0x41, 0x41, 0x41, 0x3E}, /* 'O' */
    {0x7F, 0x09, 0x09, 0x09, 0x06}, /* 'P' */
    {0x3E, 0x41, 0x51, 0x21, 0x5E}, /* 'Q' */
    {0x7F, 0x09, 0x19, 0x29, 0x46}, /* 'R' */
    {0x46, 0x49, 0x49, 0x49, 0x31}, /* 'S' */
    {0x01, 0x01, 0x7F, 0x01, 0x01}, /* 'T' */
    {0x3F, 0x40, 0x40, 0x40, 0x3F}, /* 'U' */
    {0x1F, 0x20, 0x40, 0x20, 0x1F}, /* 'V' */
    {0x3F, 0x40, 0x38, 0x40, 0x3F}, /* 'W' */
    {0x63, 0x14, 0x08, 0x14, 0x63}, /* 'X' */
    {0x07, 0x08, 0x70, 0x08, 0x07}, /* 'Y' */
    {0x61, 0x51, 0x49, 0x45, 0x43}, /* 'Z' */
    {0x00, 0x7F, 0x41, 0x41, 0x00}, /* '[' */
    {0x02, 0x04, 0x08, 0x10, 0x20}, /* '\' */
    {0x00, 0x41, 0x41, 0x7F, 0x00}, /* ']' */
    {0x04, 0x02, 0x01, 0x02, 0x04}, /* '^' */
    {0x40, 0x40, 0x40, 0x40, 0x40}, /* '_' */
    {0x00, 0x01, 0x02, 0x04, 0x00}, /* '`' */
    {0x20, 0x54, 0x54, 0x54, 0x78}, /* 'a' */
    {0x7F, 0x48, 0x44, 0x44, 0x38}, /* 'b' */
    {0x38, 0x44, 0x44, 0x44, 0x20}, /* 'c' */
    {0x38, 0x44, 0x44, 0x48, 0x7F}, /* 'd' */
    {0x38, 0x54, 0x54, 0x54, 0x18}, /* 'e' */
    {0x08, 0x7E, 0x09, 0x01, 0x02}, /* 'f' */
    {0x0C, 0x52, 0x52, 0x52, 0x3E}, /* 'g' */
    {0x7F, 0x08, 0x04, 0x04, 0x78}, /* 'h' */
    {0x00, 0x44, 0x7D, 0x40, 0x00}, /* 'i' */
    {0x20, 0x40, 0x44, 0x3D, 0x00}, /* 'j' */
    {0x7F, 0x10, 0x28, 0x44, 0x00}, /* 'k' */
    {0x00, 0x41, 0x7F, 0x40, 0x00}, /* 'l' */
    {0x7C, 0x04, 0x18, 0x04, 0x78}, /* 'm' */
    {0x7C, 0x08, 0x04, 0x04, 0x78}, /* 'n' */
    {0x38, 0x44, 0x44, 0x44, 0x38}, /* 'o' */
    {0x7C, 0x14, 0x14, 0x14, 0x08}, /* 'p' */
    {0x08, 0x14, 0x14, 0x18, 0x7C}, /* 'q' */
    {0x7C, 0x08, 0x04, 0x04, 0x08}, /* 'r' */
    {0x48, 0x54, 0x54, 0x54, 0x20}, /* 's' */
    {0x04, 0x3F, 0x44, 0x40, 0x20}, /* 't' */
    {0x3C, 0x40, 0x40, 0x20, 0x7C}, /* 'u' */
    {0x1C, 0x20, 0x40, 0x20, 0x1C}, /* 'v' */
    {0x3C, 0x40, 0x30, 0x40, 0x3C}, /* 'w' */
    {0x44, 0x28, 0x10, 0x28, 0x44}, /* 'x' */
    {0x0C, 0x50, 0x50, 0x50, 0x3C}, /* 'y' */
    {0x44, 0x64, 0x54, 0x4C, 0x44}, /* 'z' */
    {0x00, 0x08, 0x36, 0x41, 0x00}, /* '{' */
    {0x00, 0x00, 0x7F, 0x00, 0x00}, /* '|' */
    {0x00, 0x41, 0x36, 0x08, 0x00}, /* '}' */
    {0x08, 0x04, 0x08, 0x10, 0x08}, /* '~' */
};

/* =========================================================================
 * Low-Level Clipped Framebuffer Primitives (RGB565)
 * ========================================================================= */

static void fill_span(uint16_t *fb, int y, int x0, int x1, uint16_t col,
                      int clip_y0, int clip_y1) {
    if (y < clip_y0 || y >= clip_y1) {
        return;
    }
    if (x0 < 0) x0 = 0;
    if (x1 >= LCD_W) x1 = LCD_W - 1;
    if (x0 > x1) {
        return;
    }
    uint16_t *row = fb + y * LCD_W + x0;
    int count = x1 - x0 + 1;
    for (int i = 0; i < count; i++) {
        row[i] = col;
    }
}

static void fill_rect(uint16_t *fb, int x, int y, int w, int h, uint16_t col,
                      int clip_y0, int clip_y1) {
    if (w <= 0 || h <= 0) {
        return;
    }
    int x0 = (x < 0) ? 0 : x;
    int x1 = (x + w > LCD_W) ? (LCD_W - 1) : (x + w - 1);
    int y0 = (y < clip_y0) ? clip_y0 : y;
    int y1 = (y + h > clip_y1) ? (clip_y1 - 1) : (y + h - 1);
    if (x0 > x1 || y0 > y1) {
        return;
    }
    for (int py = y0; py <= y1; py++) {
        uint16_t *row = fb + py * LCD_W + x0;
        int count = x1 - x0 + 1;
        for (int i = 0; i < count; i++) {
            row[i] = col;
        }
    }
}

/* Compute horizontal pixel inset for scanline-stepped rounded corners (r=2 or r=4). */
static int corner_inset(int row, int h, int r) {
    int d = (row < h - 1 - row) ? row : (h - 1 - row);
    if (d >= r) {
        return 0;
    }
    if (r >= 4) {
        static const uint8_t inset4[4] = {2, 1, 1, 0};
        return (d < 4) ? (int)inset4[d] : 0;
    }
    if (r >= 2) {
        return (d == 0) ? 1 : 0;
    }
    return 0;
}

static void draw_round_rect(uint16_t *fb, int x, int y, int w, int h, int r,
                            uint16_t fill_col, uint16_t border_col,
                            int clip_y0, int clip_y1) {
    if (w <= 2 || h <= 2) {
        return;
    }
    if (r * 2 > w) r = w / 2;
    if (r * 2 > h) r = h / 2;

    for (int row = 0; row < h; row++) {
        int py = y + row;
        if (py < clip_y0 || py >= clip_y1) {
            continue;
        }
        int cur_in = corner_inset(row, h, r);
        int lx = x + cur_in;
        int rx = x + w - 1 - cur_in;
        if (lx > rx) {
            continue;
        }

        if (row == 0 || row == h - 1) {
            fill_span(fb, py, lx, rx, border_col, clip_y0, clip_y1);
            continue;
        }

        int prev_in = corner_inset(row - 1, h, r);
        int next_in = corner_inset(row + 1, h, r);
        int bw = 1;
        if (prev_in > cur_in && prev_in - cur_in > bw) bw = prev_in - cur_in;
        if (next_in > cur_in && next_in - cur_in > bw) bw = next_in - cur_in;

        int inner_l = lx + bw;
        int inner_r = rx - bw;
        if (inner_l <= inner_r) {
            fill_span(fb, py, lx, inner_l - 1, border_col, clip_y0, clip_y1);
            fill_span(fb, py, inner_l, inner_r, fill_col, clip_y0, clip_y1);
            fill_span(fb, py, inner_r + 1, rx, border_col, clip_y0, clip_y1);
        } else {
            fill_span(fb, py, lx, rx, border_col, clip_y0, clip_y1);
        }
    }
}

static void draw_char(uint16_t *fb, int x, int y, char ch, uint16_t col,
                      int clip_y0, int clip_y1) {
    unsigned char uc = (unsigned char)ch;
    if (uc < 0x20 || uc > 0x7E) {
        return;
    }
    const uint8_t *glyph = FONT5X7[uc - 0x20];
    for (int col_i = 0; col_i < 5; col_i++) {
        int px = x + col_i;
        if (px < 0 || px >= LCD_W) {
            continue;
        }
        uint8_t bits = glyph[col_i];
        for (int row_i = 0; row_i < 7; row_i++) {
            if (bits & (1u << row_i)) {
                int py = y + row_i;
                if (py >= clip_y0 && py < clip_y1) {
                    fb[py * LCD_W + px] = col;
                }
            }
        }
    }
}

static void draw_text(uint16_t *fb, int x, int y, const char *s, uint16_t col,
                      int clip_y0, int clip_y1) {
    int cx = x;
    for (int i = 0; s[i] != '\0'; i++) {
        draw_char(fb, cx, y, s[i], col, clip_y0, clip_y1);
        cx += FONT_CELL_W;
    }
}

/* =========================================================================
 * Public State Helpers
 * ========================================================================= */

int ui_init(UIState *ui) {
    memset(ui, 0, sizeof(*ui));
    ui->auto_scroll = 1;
    snprintf(ui->lang_badge, sizeof(ui->lang_badge), "EN");
    snprintf(ui->status_text, sizeof(ui->status_text), "RAM --.-M");
    if (!lcd_init(SCR_320x240_565)) {
        return 0;
    }
    return 1;
}

void ui_shutdown(UIState *ui) {
    (void)ui;
    lcd_init(SCR_TYPE_INVALID);
}

void ui_draw_splash(UIState *ui, const char *title,
                    const char *line1, const char *line2, const char *line3) {
    for (int i = 0; i < LCD_W * LCD_H; i++) {
        ui->fb[i] = COL_BG;
    }
    draw_round_rect(ui->fb, 20, 48, 280, 144, BUBBLE_RADIUS,
                    COL_HEADER_BG, COL_HEADER_BORDER, 0, LCD_H);
    draw_round_rect(ui->fb, 32, 60, 48, 16, 2,
                    COL_BADGE_BG, COL_USER_BORDER, 0, LCD_H);
    draw_text(ui->fb, 47, 65, "nAI", COL_BADGE_TEXT, 0, LCD_H);
    draw_text(ui->fb, 88, 65, title ? title : "v2.1", COL_HEADER_TEXT, 0, LCD_H);
    fill_rect(ui->fb, 32, 82, 256, 1, COL_HEADER_BORDER, 0, LCD_H);

    if (line1) draw_text(ui->fb, 32, 96, line1, COL_AI_TEXT, 0, LCD_H);
    if (line2) draw_text(ui->fb, 32, 114, line2, COL_AI_TEXT, 0, LCD_H);
    if (line3) draw_text(ui->fb, 32, 132, line3, COL_PILL_TEXT, 0, LCD_H);

    draw_text(ui->fb, 32, 170, "TAB:EN/FR  VAR:Calc  MENU:STEM", COL_HEADER_BORDER, 0, LCD_H);
    lcd_blit(ui->fb, SCR_320x240_565);
}

void ui_set_lang(UIState *ui, const char *badge, int is_fr) {
    snprintf(ui->lang_badge, sizeof(ui->lang_badge), "%s", badge ? badge : "EN");
    ui->is_fr = is_fr ? 1 : 0;
}

void ui_set_status(UIState *ui, const char *status) {
    snprintf(ui->status_text, sizeof(ui->status_text), "%s", status ? status : "");
}

void ui_clear_msgs(UIState *ui) {
    ui->msg_count = 0;
    ui->scroll_y = 0;
    ui->max_scroll = 0;
    ui->auto_scroll = 1;
}

int ui_add_msg(UIState *ui, int is_ai, const char *text) {
    if (ui->msg_count >= UI_MAX_MSGS) {
        memmove(&ui->msgs[0], &ui->msgs[1],
                (size_t)(UI_MAX_MSGS - 1) * sizeof(UIMsg));
        ui->msg_count = UI_MAX_MSGS - 1;
    }
    int idx = ui->msg_count++;
    UIMsg *m = &ui->msgs[idx];
    memset(m, 0, sizeof(*m));
    m->is_ai = is_ai ? 1 : 0;
    if (text && text[0] != '\0') {
        ui_msg_append_text(ui, idx, text);
    }
    ui->auto_scroll = 1;
    return idx;
}

void ui_msg_append_text(UIState *ui, int idx, const char *piece) {
    if (idx < 0 || idx >= ui->msg_count || !piece) {
        return;
    }
    UIMsg *m = &ui->msgs[idx];
    for (int i = 0; piece[i] != '\0'; i++) {
        unsigned char c = (unsigned char)piece[i];
        if (c == '\t') c = ' ';
        if (c != '\n' && (c < 0x20 || c > 0x7E)) {
            continue;
        }
        if (m->text_len + 1 >= UI_MSG_MAX_TEXT) {
            break;
        }
        m->text[m->text_len++] = (char)c;
    }
    m->text[m->text_len] = '\0';
}

void ui_msg_set_calc_pending(UIState *ui, int idx, int pending) {
    if (idx < 0 || idx >= ui->msg_count) {
        return;
    }
    UIMsg *m = &ui->msgs[idx];
    if (pending) {
        if (!m->calc_pending && m->text_len + 1 < UI_MSG_MAX_TEXT) {
            m->calc_pending = 1;
            m->text[m->text_len++] = (char)UI_CALC_PENDING_MARKER;
            m->text[m->text_len] = '\0';
        }
    } else if (m->calc_pending) {
        m->calc_pending = 0;
        for (int i = 0; i < m->text_len; i++) {
            if ((unsigned char)m->text[i] == UI_CALC_PENDING_MARKER) {
                memmove(&m->text[i], &m->text[i + 1], (size_t)(m->text_len - i));
                m->text_len--;
                break;
            }
        }
    }
}

static void ui_msg_add_entry_internal(UIState *ui, int idx, const char *expr,
                                      const char *result, int is_cas) {
    if (idx < 0 || idx >= ui->msg_count) {
        return;
    }
    UIMsg *m = &ui->msgs[idx];
    int slot = m->n_calcs;
    if (slot >= UI_MAX_CALCS_PER_MSG) {
        ui_msg_set_calc_pending(ui, idx, 0);
        return;
    }

    /* Cleanly trim leading/trailing spaces around expression. */
    while (expr && *expr == ' ') expr++;
    snprintf(m->calcs[slot].expr, UI_CALC_EXPR_CAP, "%s", expr ? expr : "");
    size_t elen = strlen(m->calcs[slot].expr);
    while (elen > 0 && m->calcs[slot].expr[elen - 1] == ' ') {
        m->calcs[slot].expr[--elen] = '\0';
    }
    snprintf(m->calcs[slot].result, UI_CALC_RES_CAP, "%s", result ? result : "ERR");
    m->calcs[slot].is_cas = is_cas ? 1 : 0;

    char marker = (char)(UI_CALC_MARKER_BASE + slot);
    m->n_calcs++;

    if (m->calc_pending) {
        m->calc_pending = 0;
        for (int i = 0; i < m->text_len; i++) {
            if ((unsigned char)m->text[i] == UI_CALC_PENDING_MARKER) {
                m->text[i] = marker;
                return;
            }
        }
    }
    if (m->text_len + 1 < UI_MSG_MAX_TEXT) {
        m->text[m->text_len++] = marker;
        m->text[m->text_len] = '\0';
    }
}

void ui_msg_add_calc(UIState *ui, int idx, const char *expr, const char *result) {
    ui_msg_add_entry_internal(ui, idx, expr, result, 0);
}

void ui_msg_add_cas(UIState *ui, int idx, const char *expr, const char *result) {
    ui_msg_add_entry_internal(ui, idx, expr, result, 1);
}

/* =========================================================================
 * Inline <plot> Sampler & 150x76 RGB565 Curve Renderer
 * ========================================================================= */

static void plot_trim(char *s) {
    while (*s == ' ') {
        memmove(s, s + 1, strlen(s));
    }
    size_t n = strlen(s);
    while (n > 0 && s[n - 1] == ' ') {
        s[--n] = '\0';
    }
}

int ui_msg_set_plot(UIState *ui, int idx, const char *spec) {
    if (!ui || idx < 0 || idx >= ui->msg_count || !spec) {
        return 0;
    }
    UIMsg *m = &ui->msgs[idx];
    memset(&m->plot, 0, sizeof(m->plot));

    char buf[160];
    snprintf(buf, sizeof(buf), "%s", spec);
    plot_trim(buf);

    /* Split optional ", xmin, xmax" respecting nested parentheses. */
    char *parts[3] = { buf, NULL, NULL };
    int np = 1;
    int depth = 0;
    for (char *p = buf; *p != '\0'; p++) {
        if (*p == '(') depth++;
        else if (*p == ')' && depth > 0) depth--;
        else if (*p == ',' && depth == 0 && np < 3) {
            *p = '\0';
            parts[np++] = p + 1;
        }
    }
    plot_trim(parts[0]);
    if (parts[0][0] == '\0') {
        return 0;
    }

    double xmin = -10.0, xmax = 10.0;
    if (np >= 2) {
        int e1 = 0;
        plot_trim(parts[1]);
        double v1 = nspire_eval_expr(parts[1], 0.0, 0, &e1);
        if (e1 == 0) xmin = v1;
    }
    if (np >= 3) {
        int e2 = 0;
        plot_trim(parts[2]);
        double v2 = nspire_eval_expr(parts[2], 0.0, 0, &e2);
        if (e2 == 0) xmax = v2;
    }
    if (xmax <= xmin) {
        xmin = -10.0;
        xmax = 10.0;
    }

    double ys[UI_PLOT_W];
    uint8_t valid[UI_PLOT_W];
    double sorted[UI_PLOT_W];
    int n_valid = 0;

    for (int i = 0; i < UI_PLOT_W; i++) {
        double xv = xmin + (xmax - xmin) * ((double)i / (double)(UI_PLOT_W - 1));
        int err = 0;
        double yv = nspire_eval_expr(parts[0], xv, 1, &err);
        if (err == 0 && isfinite(yv) && fabs(yv) < 1e6) {
            ys[i] = yv;
            valid[i] = 1;
            sorted[n_valid++] = yv;
        } else {
            ys[i] = 0.0;
            valid[i] = 0;
        }
    }
    if (n_valid < 2) {
        return 0;
    }

    /* Sort sample Y values to clamp asymptote spikes cleanly via 5th..95th pct span. */
    for (int i = 0; i < n_valid; i++) {
        for (int j = i + 1; j < n_valid; j++) {
            if (sorted[j] < sorted[i]) {
                double t = sorted[i];
                sorted[i] = sorted[j];
                sorted[j] = t;
            }
        }
    }

    double ymin = sorted[0];
    double ymax = sorted[n_valid - 1];
    if (n_valid >= 20) {
        int p5 = n_valid / 20;
        int p95 = n_valid - 1 - p5;
        double robust_span = sorted[p95] - sorted[p5];
        if (robust_span > 1e-9 && (ymax - ymin) > 6.0 * robust_span) {
            ymin = sorted[p5] - 0.15 * robust_span;
            ymax = sorted[p95] + 0.15 * robust_span;
        }
    }
    if (fabs(ymax - ymin) < 1e-6) {
        ymin -= 1.0;
        ymax += 1.0;
    } else {
        double pad = 0.08 * (ymax - ymin);
        ymin -= pad;
        ymax += pad;
    }

    snprintf(m->plot.expr, sizeof(m->plot.expr), "%s", parts[0]);
    m->plot.xmin = xmin;
    m->plot.xmax = xmax;
    m->plot.ymin = ymin;
    m->plot.ymax = ymax;

    double span = ymax - ymin;
    for (int i = 0; i < UI_PLOT_W; i++) {
        if (!valid[i]) {
            m->plot.py[i] = -1;
            continue;
        }
        double norm = (ys[i] - ymin) / span;
        if (norm < -0.05 || norm > 1.05) {
            m->plot.py[i] = -1;
            continue;
        }
        int py = (int)round((double)(UI_PLOT_H - 1) * (1.0 - norm));
        if (py < 0) py = 0;
        if (py >= UI_PLOT_H) py = UI_PLOT_H - 1;
        m->plot.py[i] = (int8_t)py;
    }
    m->plot.active = 1;
    return 1;
}

static void draw_line_clipped(uint16_t *fb, int x0, int y0, int x1, int y1,
                              uint16_t col, int clip_x0, int clip_x1,
                              int clip_y0, int clip_y1) {
    int dx = (x1 > x0) ? (x1 - x0) : (x0 - x1);
    int sx = (x0 < x1) ? 1 : -1;
    int dy = -((y1 > y0) ? (y1 - y0) : (y0 - y1));
    int sy = (y0 < y1) ? 1 : -1;
    int err = dx + dy;

    for (;;) {
        if (x0 >= clip_x0 && x0 < clip_x1 && y0 >= clip_y0 && y0 < clip_y1) {
            fb[y0 * LCD_W + x0] = col;
        }
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static int draw_plot_box(uint16_t *fb, const UIPlotEntry *pl, int px, int py,
                         int box_w, int draw) {
    int pw = (box_w < UI_PLOT_W) ? box_w : UI_PLOT_W;
    int ph = UI_PLOT_H;
    int total_h = ph + 14; /* 150x76 plot canvas + 12px caption below */
    if (!draw) {
        return total_h;
    }

    int cy0 = CHAT_TOP;
    int cy1 = CHAT_BOTTOM;
    draw_round_rect(fb, px, py, pw, ph, 2, COL_DRAWER_BG, COL_HEADER_BORDER, cy0, cy1);

    /* Subtle 4x4 grid */
    for (int g = 1; g < 4; g++) {
        int gx = px + (pw * g) / 4;
        int gy = py + (ph * g) / 4;
        fill_span(fb, gy, px + 1, px + pw - 2, COL_PLOT_GRID, cy0, cy1);
        for (int yy = py + 1; yy < py + ph - 1; yy++) {
            if (yy >= cy0 && yy < cy1) {
                fb[yy * LCD_W + gx] = COL_PLOT_GRID;
            }
        }
    }

    /* Draw X (y=0) and Y (x=0) axes if inside viewport */
    if (pl->ymin <= 0.0 && pl->ymax >= 0.0) {
        double ynorm = (0.0 - pl->ymin) / (pl->ymax - pl->ymin);
        int zy = py + (int)round((double)(ph - 1) * (1.0 - ynorm));
        if (zy > py && zy < py + ph - 1) {
            fill_span(fb, zy, px + 1, px + pw - 2, COL_PLOT_AXIS, cy0, cy1);
        }
    }
    if (pl->xmin <= 0.0 && pl->xmax >= 0.0) {
        double xnorm = (0.0 - pl->xmin) / (pl->xmax - pl->xmin);
        int zx = px + (int)round((double)(pw - 1) * xnorm);
        if (zx > px && zx < px + pw - 1) {
            for (int yy = py + 1; yy < py + ph - 1; yy++) {
                if (yy >= cy0 && yy < cy1) {
                    fb[yy * LCD_W + zx] = COL_PLOT_AXIS;
                }
            }
        }
    }

    /* Connected curve segments (skip steep asymptote jumps > ph/2) */
    int clip_y0 = (py + 1 > cy0) ? (py + 1) : cy0;
    int clip_y1 = (py + ph - 1 < cy1) ? (py + ph - 1) : cy1;
    int prev_x = -1, prev_y = -1;
    for (int i = 0; i < pw; i++) {
        int sidx = (pw == UI_PLOT_W) ? i : ((i * (UI_PLOT_W - 1)) / ((pw > 1) ? (pw - 1) : 1));
        int sy = pl->py[sidx];
        if (sy < 0) {
            prev_x = -1;
            prev_y = -1;
            continue;
        }
        int cur_x = px + i;
        int cur_y = py + sy;
        if (cur_y <= py) cur_y = py + 1;
        if (cur_y >= py + ph - 1) cur_y = py + ph - 2;
        if (prev_x >= 0) {
            int dy = cur_y - prev_y;
            if (dy < 0) dy = -dy;
            if (dy <= ph / 2) {
                draw_line_clipped(fb, prev_x, prev_y, cur_x, cur_y, COL_PLOT_CURVE,
                                  px + 1, px + pw - 1, clip_y0, clip_y1);
            }
        } else if (cur_x >= px + 1 && cur_x < px + pw - 1 &&
                   cur_y >= clip_y0 && cur_y < clip_y1) {
            fb[cur_y * LCD_W + cur_x] = COL_PLOT_CURVE;
        }
        prev_x = cur_x;
        prev_y = cur_y;
    }

    char x0s[16], x1s[16], cap[64];
    nspire_format_num(pl->xmin, x0s, sizeof(x0s));
    nspire_format_num(pl->xmax, x1s, sizeof(x1s));
    snprintf(cap, sizeof(cap), "y=%.20s [%.12s,%.12s]", pl->expr, x0s, x1s);
    draw_text(fb, px + 2, py + ph + 3, cap, COL_CAS_PILL_TEXT, cy0, cy1);
    return total_h;
}

/* =========================================================================
 * Unified Chat Bubble Measure & Render Engine
 * ========================================================================= */

static void format_pill_label(const UIMsg *m, int is_pending, int slot,
                              int show_drawer, int max_chars, char *out, size_t cap) {
    if (is_pending) {
        snprintf(out, cap, "...");
        return;
    }
    const char *res = m->calcs[slot].result;
    char arrow = show_drawer ? 'v' : '>';
    int rlen = (int)strlen(res);
    if (max_chars > 6 && rlen + 2 > max_chars) {
        int keep = max_chars - 5;
        if (keep < 1) keep = 1;
        if (keep > 64) keep = 64;
        snprintf(out, cap, "%.*s... %c", keep, res, arrow);
        return;
    }
    snprintf(out, cap, "%.96s %c", res, arrow);
}

static int calc_drawer_box(uint16_t *fb, const UIMsg *m, int dx, int dy, int dw, int draw) {
    int max_chars = (dw - 8) / FONT_CELL_W;
    if (max_chars < 10) max_chars = 10;

    int total_rows = 0;
    for (int k = 0; k < m->n_calcs; k++) {
        char line_buf[224];
        snprintf(line_buf, sizeof(line_buf), "%s: %s = %s",
                 m->calcs[k].is_cas ? "CAS" : "C",
                 m->calcs[k].expr, m->calcs[k].result);
        int len = (int)strlen(line_buf);
        int rows_k = (len + max_chars - 1) / max_chars;
        total_rows += (rows_k < 1) ? 1 : rows_k;
    }

    int dh = 6 + total_rows * 9;
    if (!draw) {
        return dh;
    }

    draw_round_rect(fb, dx, dy, dw, dh, 2,
                    COL_DRAWER_BG, COL_DRAWER_BORDER, CHAT_TOP, CHAT_BOTTOM);
    int cur_row = 0;
    for (int k = 0; k < m->n_calcs; k++) {
        char line_buf[224];
        snprintf(line_buf, sizeof(line_buf), "%s: %s = %s",
                 m->calcs[k].is_cas ? "CAS" : "C",
                 m->calcs[k].expr, m->calcs[k].result);
        int len = (int)strlen(line_buf);
        int rows_k = (len + max_chars - 1) / max_chars;
        if (rows_k < 1) rows_k = 1;
        for (int r = 0; r < rows_k; r++) {
            char chunk[64];
            int off = r * max_chars;
            int take = len - off;
            if (take > max_chars) take = max_chars;
            if (take >= (int)sizeof(chunk)) take = (int)sizeof(chunk) - 1;
            memcpy(chunk, line_buf + off, (size_t)take);
            chunk[take] = '\0';
            draw_text(fb, dx + 4, dy + 4 + (cur_row + r) * 9,
                      chunk, COL_DRAWER_TEXT, CHAT_TOP, CHAT_BOTTOM);
        }
        cur_row += rows_k;
    }
    return dh;
}

/*
 * Single source of truth for wrapping, inline calc pills, and optional VAR drawer.
 * When `draw == 0`, returns bubble height in pixels and sets *out_max_line_w.
 * When `draw == 1`, renders at (bx, by) clipped strictly to [CHAT_TOP, CHAT_BOTTOM).
 */
static int measure_or_draw_msg(uint16_t *fb, const UIMsg *m, int bx, int by, int bw,
                               int show_drawer, int draw, int *out_max_line_w) {
    int inner_w = bw - 2 * BUBBLE_PAD_X;
    if (inner_w < 24) inner_w = 24;

    if (draw) {
        uint16_t bg = m->is_ai ? COL_AI_BG : COL_USER_BG;
        uint16_t brd = m->is_ai ? COL_AI_BORDER : COL_USER_BORDER;
        int full_h = measure_or_draw_msg(fb, m, bx, by, bw, show_drawer, 0, NULL);
        draw_round_rect(fb, bx, by, bw, full_h, BUBBLE_RADIUS, bg, brd,
                        CHAT_TOP, CHAT_BOTTOM);
    }

    uint16_t text_col = m->is_ai ? COL_AI_TEXT : COL_USER_TEXT;
    int pen_x = 0;
    int pen_y = BUBBLE_PAD_Y;
    int max_w = 0;
    int line_has_pill = 0;

    const char *p = m->text;
    while (*p != '\0') {
        unsigned char uc = (unsigned char)*p;
        if (uc == '\n') {
            if (pen_x > max_w) max_w = pen_x;
            pen_y += line_has_pill ? (FONT_LINE_H + 3) : FONT_LINE_H;
            pen_x = 0;
            line_has_pill = 0;
            p++;
            continue;
        }

        if ((uc >= UI_CALC_MARKER_BASE && uc < UI_CALC_MARKER_BASE + UI_MAX_CALCS_PER_MSG) ||
            uc == UI_CALC_PENDING_MARKER) {
            int is_pending = (uc == UI_CALC_PENDING_MARKER);
            int slot = (int)uc - UI_CALC_MARKER_BASE;
            if (!is_pending && (slot < 0 || slot >= m->n_calcs)) {
                p++;
                continue;
            }
            char plabel[104];
            int max_pill_chars = (inner_w - 8) / FONT_CELL_W;
            if (max_pill_chars > 96) max_pill_chars = 96;
            format_pill_label(m, is_pending, slot, show_drawer, max_pill_chars,
                              plabel, sizeof(plabel));
            int pill_text_w = (int)strlen(plabel) * FONT_CELL_W;
            int pill_w = pill_text_w + 8; /* 4px L/R pad inside pill */
            if (pill_w > inner_w) pill_w = inner_w;

            if (pen_x > 0 && pen_x + pill_w > inner_w) {
                if (pen_x > max_w) max_w = pen_x;
                pen_y += line_has_pill ? (FONT_LINE_H + 3) : FONT_LINE_H;
                pen_x = 0;
                line_has_pill = 0;
            }
            if (draw) {
                int px = bx + BUBBLE_PAD_X + pen_x;
                int py = by + pen_y - 1;
                int is_cas_pill = (!is_pending && m->calcs[slot].is_cas);
                uint16_t pbg  = is_cas_pill ? COL_CAS_PILL_BG : COL_PILL_BG;
                uint16_t pbrd = is_cas_pill ? COL_CAS_PILL_BORDER : COL_PILL_BORDER;
                uint16_t ptxt = is_cas_pill ? COL_CAS_PILL_TEXT : COL_PILL_TEXT;
                draw_round_rect(fb, px, py, pill_w, 11, 2, pbg, pbrd, CHAT_TOP, CHAT_BOTTOM);
                draw_text(fb, px + 4, py + 2, plabel, ptxt, CHAT_TOP, CHAT_BOTTOM);
            }
            pen_x += pill_w + 2;
            line_has_pill = 1;
            if (pen_x > max_w) max_w = pen_x;
            p++;
            continue;
        }

        if (*p == ' ') {
            if (pen_x > 0 && pen_x + FONT_CELL_W <= inner_w) {
                pen_x += FONT_CELL_W;
            }
            p++;
            continue;
        }

        /* Read next whitespace/control-delimited word. */
        int wchars = 0;
        while (p[wchars] != '\0') {
            unsigned char wc = (unsigned char)p[wchars];
            if (wc == ' ' || wc == '\n' || wc < 0x20) {
                break;
            }
            wchars++;
        }

        int word_w = wchars * FONT_CELL_W;
        if (pen_x > 0 && pen_x + word_w > inner_w) {
            if (pen_x > max_w) max_w = pen_x;
            pen_y += line_has_pill ? (FONT_LINE_H + 3) : FONT_LINE_H;
            pen_x = 0;
            line_has_pill = 0;
        }

        /* Emit word (wrapping mid-word if wider than a single line). */
        for (int i = 0; i < wchars; i++) {
            if (pen_x + FONT_CELL_W > inner_w && pen_x > 0) {
                if (pen_x > max_w) max_w = pen_x;
                pen_y += line_has_pill ? (FONT_LINE_H + 3) : FONT_LINE_H;
                pen_x = 0;
                line_has_pill = 0;
            }
            if (draw) {
                draw_char(fb, bx + BUBBLE_PAD_X + pen_x, by + pen_y,
                          p[i], text_col, CHAT_TOP, CHAT_BOTTOM);
            }
            pen_x += FONT_CELL_W;
        }
        if (pen_x > max_w) max_w = pen_x;
        p += wchars;
    }

    int last_row_h = line_has_pill ? (FONT_LINE_H + 2) : FONT_LINE_H;
    int text_end_y = pen_y + ((m->text_len > 0) ? last_row_h : FONT_LINE_H);

    /* Optional inline 150x76 RGB565 <plot> curve */
    if (m->is_ai && m->plot.active) {
        int plot_h = draw_plot_box(fb, &m->plot, bx + BUBBLE_PAD_X, by + text_end_y + 2,
                                   inner_w, draw);
        int plot_w_used = (inner_w < UI_PLOT_W) ? inner_w : UI_PLOT_W;
        if (plot_w_used > max_w) max_w = plot_w_used;
        text_end_y += 2 + plot_h + 2;
    }

    /* Optional KEY_NSPIRE_VAR inset drawer inside AI bubbles */
    if (show_drawer && m->is_ai && m->n_calcs > 0) {
        int drawer_h = calc_drawer_box(fb, m, bx + BUBBLE_PAD_X, by + text_end_y + 2,
                                       inner_w, draw);
        if (inner_w > max_w) max_w = inner_w;
        text_end_y += 2 + drawer_h + 2;
    }

    if (out_max_line_w) {
        *out_max_line_w = max_w;
    }
    return text_end_y + BUBBLE_PAD_Y - 1;
}

static void compute_msg_box(UIState *ui, const UIMsg *m, int *out_x, int *out_w) {
#if LAYOUT_STAGGERED
    if (m->is_ai) {
        *out_w = ((LCD_W - 12) * 90) / 100; /* ~277 px */
        *out_x = 6;
    } else {
        int max_w = ((LCD_W - 12) * 78) / 100; /* ~240 px */
        int nat_w = 0;
        measure_or_draw_msg(ui->fb, m, 0, 0, max_w,
                            ui->show_calc_drawer, 0, &nat_w);
        int bw = nat_w + 2 * BUBBLE_PAD_X;
        if (bw < 44) bw = 44;
        if (bw > max_w) bw = max_w;
        *out_w = bw;
        *out_x = LCD_W - 6 - bw;
    }
#else
    (void)ui;
    (void)m;
    *out_x = 6;
    *out_w = LCD_W - 12;
#endif
}

/* =========================================================================
 * Header, Input Bar, Menu Overlay & Full Frame Render
 * ========================================================================= */

typedef struct {
    const char *label;
    const char *insert_text;   /* NULL for non-insert actions */
    int         cursor_offset; /* >=0: offset from insert pos; -1: end of inserted text */
    UIAction    action;        /* UI_ACT_* when insert_text == NULL */
    int         toggle_var;    /* 1 to toggle show_calc_drawer */
} MenuItem;

#define UI_MENU_ITEMS 11

static const MenuItem MENU_EN[UI_MENU_ITEMS] = {
    {"Ohm: R = ? if V = , I = ",   "R = ? if V = , I = ", 13, UI_ACT_NONE,        0},
    {"Freq: f = ? if T =  ms",     "f = ? if T =  ms",    13, UI_ACT_NONE,        0},
    {"Power: P = ? if V = , I = ", "P = ? if V = , I = ", 13, UI_ACT_NONE,        0},
    {"Unit: + mA",                 " mA",                -1, UI_ACT_NONE,        0},
    {"Unit: + kohm",               " kohm",              -1, UI_ACT_NONE,        0},
    {"Unit: + km/h",               " km/h",              -1, UI_ACT_NONE,        0},
    {"Run /demo prompt",           NULL,                 -1, UI_ACT_DEMO,        0},
    {"Toggle calc drawer [VAR]",   NULL,                 -1, UI_ACT_NONE,        1},
    {"Switch EN / FR [TAB]",       NULL,                 -1, UI_ACT_SWITCH_LANG, 0},
    {"Clear chat history [DOC]",   NULL,                 -1, UI_ACT_CLEAR,       0},
    {"Exit nAI",                   NULL,                 -1, UI_ACT_QUIT,        0}
};

static const MenuItem MENU_FR[UI_MENU_ITEMS] = {
    {"Ohm: R = ? si U = , I = ",   "R = ? si U = , I = ", 13, UI_ACT_NONE,        0},
    {"Freq: f = ? si T =  ms",     "f = ? si T =  ms",    13, UI_ACT_NONE,        0},
    {"Puiss: P = ? si U = , I = ", "P = ? si U = , I = ", 13, UI_ACT_NONE,        0},
    {"Unite: + mA",                " mA",                -1, UI_ACT_NONE,        0},
    {"Unite: + kohm",              " kohm",              -1, UI_ACT_NONE,        0},
    {"Unite: + km/h",              " km/h",              -1, UI_ACT_NONE,        0},
    {"Lancer /demo",               NULL,                 -1, UI_ACT_DEMO,        0},
    {"Details calcul [VAR]",       NULL,                 -1, UI_ACT_NONE,        1},
    {"Changer FR / EN [TAB]",      NULL,                 -1, UI_ACT_SWITCH_LANG, 0},
    {"Effacer discussion [DOC]",   NULL,                 -1, UI_ACT_CLEAR,       0},
    {"Quitter nAI",                NULL,                 -1, UI_ACT_QUIT,        0}
};

static const char *menu_label(int is_fr, int idx) {
    if (idx < 0 || idx >= UI_MENU_ITEMS) {
        return "";
    }
    return is_fr ? MENU_FR[idx].label : MENU_EN[idx].label;
}

static void render_header(UIState *ui) {
    fill_rect(ui->fb, 0, 0, LCD_W, HEADER_H - 1, COL_HEADER_BG, 0, HEADER_H);
    fill_rect(ui->fb, 0, HEADER_H - 1, LCD_W, 1, COL_HEADER_BORDER, 0, HEADER_H);

    draw_text(ui->fb, 6, 6, "nAI v2.1", COL_HEADER_TEXT, 0, HEADER_H);

    int badge_w = (int)strlen(ui->lang_badge) * FONT_CELL_W + 8;
    if (badge_w < 20) badge_w = 20;
    draw_round_rect(ui->fb, 58, 3, badge_w, 13, 2,
                    COL_BADGE_BG, COL_USER_BORDER, 0, HEADER_H);
    draw_text(ui->fb, 62, 6, ui->lang_badge, COL_BADGE_TEXT, 0, HEADER_H);

    if (ui->show_calc_drawer) {
        int cx = 58 + badge_w + 4;
        draw_round_rect(ui->fb, cx, 3, 25, 13, 2,
                        COL_PILL_BG, COL_PILL_BORDER, 0, HEADER_H);
        draw_text(ui->fb, cx + 4, 6, "VAR", COL_PILL_TEXT, 0, HEADER_H);
    }

    int st_len = (int)strlen(ui->status_text);
    if (st_len > 0) {
        int min_sx = 58 + badge_w + (ui->show_calc_drawer ? 33 : 6);
        int sx = LCD_W - 6 - st_len * FONT_CELL_W;
        if (sx < min_sx) sx = min_sx;
        draw_text(ui->fb, sx, 6, ui->status_text,
                  ui->generating ? COL_PILL_TEXT : COL_AI_TEXT, 0, HEADER_H);
    }
}

static void render_input_bar(UIState *ui) {
    fill_rect(ui->fb, 0, CHAT_BOTTOM, LCD_W, 1, COL_HEADER_BORDER, CHAT_BOTTOM, LCD_H);
    fill_rect(ui->fb, 0, CHAT_BOTTOM + 1, LCD_W, INPUT_H - 1,
              COL_INPUT_BG, CHAT_BOTTOM, LCD_H);

    int ty = CHAT_BOTTOM + 8;
    draw_text(ui->fb, 6, ty, ">", COL_CURSOR, CHAT_BOTTOM, LCD_H);

    int text_x = 16;
    int max_x = LCD_W - 18;
    int max_chars = (max_x - text_x) / FONT_CELL_W;
    if (max_chars > 63) max_chars = 63;

    int cursor = ui->input_cursor;
    if (cursor < 0) cursor = 0;
    if (cursor > ui->input_len) cursor = ui->input_len;

    int start = 0;
    if (cursor > max_chars) {
        start = cursor - max_chars;
    }

    char vis[64];
    int vis_len = ui->input_len - start;
    if (vis_len < 0) vis_len = 0;
    if (vis_len > max_chars) vis_len = max_chars;
    memcpy(vis, ui->input + start, (size_t)vis_len);
    vis[vis_len] = '\0';

    draw_text(ui->fb, text_x, ty, vis, COL_USER_TEXT, CHAT_BOTTOM, LCD_H);

    int cur_x = text_x + (cursor - start) * FONT_CELL_W;
    if (!ui->generating) {
        if (cursor < ui->input_len && cur_x + 6 <= max_x + 4) {
            fill_rect(ui->fb, cur_x, ty - 1, 6, 9, COL_CURSOR, CHAT_BOTTOM, LCD_H);
            draw_char(ui->fb, cur_x, ty, ui->input[cursor], COL_BG, CHAT_BOTTOM, LCD_H);
        } else if (cur_x + 5 < max_x + 4) {
            fill_rect(ui->fb, cur_x, ty - 1, 5, 9, COL_CURSOR, CHAT_BOTTOM, LCD_H);
        }
    }

    if (ui->shift_held || ui->ctrl_held) {
        const char *mod = ui->ctrl_held ? "C" : "S";
        draw_round_rect(ui->fb, LCD_W - 16, CHAT_BOTTOM + 5, 12, 13, 2,
                        COL_BADGE_BG, COL_BADGE_BG, CHAT_BOTTOM, LCD_H);
        draw_text(ui->fb, LCD_W - 13, ty, mod, COL_HEADER_TEXT, CHAT_BOTTOM, LCD_H);
    }
}

static void render_menu_overlay(UIState *ui) {
    int mx = 22;
    int my = 16;
    int mw = 276;
    int mh = 206;
    draw_round_rect(ui->fb, mx, my, mw, mh, BUBBLE_RADIUS,
                    COL_DRAWER_BG, COL_HEADER_BORDER, 0, LCD_H);
    draw_text(ui->fb, mx + 10, my + 6,
              ui->is_fr ? "MENU STEM [Up/Dn/Enter]" : "STEM MENU [Up/Dn/Enter]",
              COL_PILL_TEXT, 0, LCD_H);
    fill_rect(ui->fb, mx + 6, my + 18, mw - 12, 1, COL_HEADER_BORDER, 0, LCD_H);

    for (int i = 0; i < UI_MENU_ITEMS; i++) {
        int ry = my + 24 + i * 16;
        if (i == ui->menu_sel) {
            draw_round_rect(ui->fb, mx + 6, ry - 2, mw - 12, 14, 2,
                            COL_USER_BG, COL_USER_BORDER, 0, LCD_H);
        }
        draw_text(ui->fb, mx + 12, ry + 1, menu_label(ui->is_fr, i),
                  (i == ui->menu_sel) ? COL_USER_TEXT : COL_AI_TEXT, 0, LCD_H);
    }
}

/* =========================================================================
 * Scratchpad-Style Math Popup Grids (trig, Ctrl+pi Constants, Catalog CAS)
 * ========================================================================= */

static const char *const POPUP_TRIG_ITEMS[6] = {
    "sin(", "cos(", "tan(",
    "asin(", "acos(", "atan("
};

static const char *const POPUP_CONST_ITEMS[6] = {
    "pi", "e", "i",
    "sqrt(", "abs(", "inf"
};

static const char *const POPUP_CAS_ITEMS[8] = {
    "solve(", "diff(", "integrate(", "factor(",
    "expand(", "abs(", "angle(", "plot "
};

static void popup_grid_meta(int mode, int *out_cols, int *out_rows, int *out_count,
                            const char *const **out_items, const char **out_title) {
    if (mode == UI_POPUP_TRIG) {
        *out_cols = 3; *out_rows = 2; *out_count = 6;
        *out_items = POPUP_TRIG_ITEMS;
        *out_title = "Trig [Arrows/Enter/Esc]";
    } else if (mode == UI_POPUP_CONST) {
        *out_cols = 3; *out_rows = 2; *out_count = 6;
        *out_items = POPUP_CONST_ITEMS;
        *out_title = "Constants & Ops [Enter]";
    } else if (mode == UI_POPUP_CAS) {
        *out_cols = 4; *out_rows = 2; *out_count = 8;
        *out_items = POPUP_CAS_ITEMS;
        *out_title = "CAS & Plot [Arrows/Enter]";
    } else {
        *out_cols = 1; *out_rows = 1; *out_count = 0;
        *out_items = NULL;
        *out_title = "";
    }
}

void ui_open_popup(UIState *ui, UIPopupMode mode) {
    if (!ui) return;
    if (mode == UI_POPUP_NONE || ui->popup_mode == (int)mode) {
        ui->popup_mode = UI_POPUP_NONE;
        ui->popup_sel = 0;
        return;
    }
    ui->menu_open = 0;
    ui->popup_mode = (int)mode;
    ui->popup_sel = 0;
}

void ui_popup_move(UIState *ui, int dx, int dy) {
    if (!ui || ui->popup_mode == UI_POPUP_NONE) return;
    int cols = 1, rows = 1, count = 0;
    const char *const *items = NULL;
    const char *title = NULL;
    popup_grid_meta(ui->popup_mode, &cols, &rows, &count, &items, &title);
    if (count <= 0) return;

    int col = ui->popup_sel % cols;
    int row = ui->popup_sel / cols;
    col = (col + dx + cols) % cols;
    row = (row + dy + rows) % rows;
    int next = row * cols + col;
    if (next >= count) next = count - 1;
    ui->popup_sel = next;
}

void ui_popup_confirm(UIState *ui) {
    if (!ui || ui->popup_mode == UI_POPUP_NONE) return;
    int cols = 1, rows = 1, count = 0;
    const char *const *items = NULL;
    const char *title = NULL;
    popup_grid_meta(ui->popup_mode, &cols, &rows, &count, &items, &title);
    if (items && ui->popup_sel >= 0 && ui->popup_sel < count) {
        ui_insert_text(ui, items[ui->popup_sel], -1);
    }
    ui->popup_mode = UI_POPUP_NONE;
    ui->popup_sel = 0;
}

static void render_popup_grid(UIState *ui) {
    int cols = 1, rows = 1, count = 0;
    const char *const *items = NULL;
    const char *title = NULL;
    popup_grid_meta(ui->popup_mode, &cols, &rows, &count, &items, &title);
    if (!items || count <= 0) return;

    int is_cas = (ui->popup_mode == UI_POPUP_CAS);
    int cell_w = is_cas ? 70 : 72;
    int cell_h = 19;
    int gap_x = is_cas ? 4 : 6;
    int gap_y = 5;
    int pad_x = 6;
    int pw = 2 * pad_x + cols * cell_w + (cols - 1) * gap_x;
    int ph = 24 + rows * cell_h + (rows - 1) * gap_y + 6;
    int px = (LCD_W - pw) / 2;
    int py = CHAT_BOTTOM - ph - 4;

    draw_round_rect(ui->fb, px, py, pw, ph, BUBBLE_RADIUS,
                    COL_DRAWER_BG,
                    is_cas ? COL_CAS_PILL_BORDER : COL_HEADER_BORDER,
                    0, LCD_H);
    draw_text(ui->fb, px + 8, py + 5, title,
              is_cas ? COL_CAS_PILL_TEXT : COL_PILL_TEXT, 0, LCD_H);
    fill_rect(ui->fb, px + 6, py + 16, pw - 12, 1, COL_HEADER_BORDER, 0, LCD_H);

    for (int i = 0; i < count; i++) {
        int r = i / cols;
        int c = i % cols;
        int cx = px + pad_x + c * (cell_w + gap_x);
        int cy = py + 22 + r * (cell_h + gap_y);
        int sel = (i == ui->popup_sel);

        uint16_t bg  = sel ? (is_cas ? COL_CAS_PILL_BG : COL_USER_BG) : COL_HEADER_BG;
        uint16_t brd = sel ? (is_cas ? COL_CAS_PILL_BORDER : COL_USER_BORDER) : COL_HEADER_BORDER;
        uint16_t txt = sel ? COL_BADGE_TEXT : COL_AI_TEXT;

        draw_round_rect(ui->fb, cx, cy, cell_w, cell_h, 2, bg, brd, 0, LCD_H);
        int tlen = (int)strlen(items[i]);
        int tx = cx + (cell_w - tlen * FONT_CELL_W) / 2;
        if (tx < cx + 2) tx = cx + 2;
        draw_text(ui->fb, tx, cy + 6, items[i], txt, 0, LCD_H);
    }
}

void ui_render(UIState *ui) {
    /* 1. Fill background */
    for (int i = 0; i < LCD_W * LCD_H; i++) {
        ui->fb[i] = COL_BG;
    }

    /* 2. Measure total chat height & clamp scroll */
    int xs[UI_MAX_MSGS];
    int ws[UI_MAX_MSGS];
    int hs[UI_MAX_MSGS];
    int total_h = 6;
    for (int i = 0; i < ui->msg_count; i++) {
        compute_msg_box(ui, &ui->msgs[i], &xs[i], &ws[i]);
        hs[i] = measure_or_draw_msg(ui->fb, &ui->msgs[i], 0, 0, ws[i],
                                    ui->show_calc_drawer, 0, NULL);
        total_h += hs[i] + 6;
    }

    int view_h = CHAT_BOTTOM - CHAT_TOP;
    ui->max_scroll = (total_h > view_h) ? (total_h - view_h) : 0;
    if (ui->auto_scroll) {
        ui->scroll_y = ui->max_scroll;
    }
    if (ui->scroll_y < 0) ui->scroll_y = 0;
    if (ui->scroll_y > ui->max_scroll) ui->scroll_y = ui->max_scroll;

    /* 3. Draw visible bubbles clipped cleanly to [CHAT_TOP, CHAT_BOTTOM) */
    int cur_y = CHAT_TOP + 6 - ui->scroll_y;
    for (int i = 0; i < ui->msg_count; i++) {
        if (cur_y + hs[i] > CHAT_TOP && cur_y < CHAT_BOTTOM) {
            measure_or_draw_msg(ui->fb, &ui->msgs[i], xs[i], cur_y, ws[i],
                                ui->show_calc_drawer, 1, NULL);
        }
        cur_y += hs[i] + 6;
    }

    /* Subtle scrollbar indicator when chat overflows viewport */
    if (ui->max_scroll > 0) {
        int bar_h = (view_h * view_h) / total_h;
        if (bar_h < 12) bar_h = 12;
        int track = view_h - bar_h - 4;
        int bar_y = CHAT_TOP + 2 + (track * ui->scroll_y) / ui->max_scroll;
        fill_rect(ui->fb, LCD_W - 3, bar_y, 2, bar_h, COL_HEADER_BORDER,
                  CHAT_TOP, CHAT_BOTTOM);
    }

    /* 4. Header, Input Bar, Optional STEM Menu or Math Popup Overlay */
    render_header(ui);
    render_input_bar(ui);
    if (ui->menu_open) {
        render_menu_overlay(ui);
    } else if (ui->popup_mode != UI_POPUP_NONE) {
        render_popup_grid(ui);
    }

    ui->frame_count++;
    lcd_blit(ui->fb, SCR_320x240_565);
}

/* =========================================================================
 * Keypad Polling & Action Dispatch
 * ========================================================================= */

static int poll_ascii_char(int shift, int ctrl) {
    if (isKeyPressed(KEY_NSPIRE_A)) return shift ? 'A' : 'a';
    if (isKeyPressed(KEY_NSPIRE_B)) return shift ? 'B' : 'b';
    if (isKeyPressed(KEY_NSPIRE_C)) return shift ? 'C' : 'c';
    if (isKeyPressed(KEY_NSPIRE_D)) return shift ? 'D' : 'd';
    if (isKeyPressed(KEY_NSPIRE_E)) return shift ? 'E' : 'e';
    if (isKeyPressed(KEY_NSPIRE_F)) return shift ? 'F' : 'f';
    if (isKeyPressed(KEY_NSPIRE_G)) return shift ? 'G' : 'g';
    if (isKeyPressed(KEY_NSPIRE_H)) return shift ? 'H' : 'h';
    if (isKeyPressed(KEY_NSPIRE_I)) return shift ? 'I' : 'i';
    if (isKeyPressed(KEY_NSPIRE_J)) return shift ? 'J' : 'j';
    if (isKeyPressed(KEY_NSPIRE_K)) return shift ? 'K' : 'k';
    if (isKeyPressed(KEY_NSPIRE_L)) return shift ? 'L' : 'l';
    if (isKeyPressed(KEY_NSPIRE_M)) return shift ? 'M' : 'm';
    if (isKeyPressed(KEY_NSPIRE_N)) return shift ? 'N' : 'n';
    if (isKeyPressed(KEY_NSPIRE_O)) return shift ? 'O' : 'o';
    if (isKeyPressed(KEY_NSPIRE_P)) return shift ? 'P' : 'p';
    if (isKeyPressed(KEY_NSPIRE_Q)) return shift ? 'Q' : 'q';
    if (isKeyPressed(KEY_NSPIRE_R)) return shift ? 'R' : 'r';
    if (isKeyPressed(KEY_NSPIRE_S)) return shift ? 'S' : 's';
    if (isKeyPressed(KEY_NSPIRE_T)) return shift ? 'T' : 't';
    if (isKeyPressed(KEY_NSPIRE_U)) return shift ? 'U' : 'u';
    if (isKeyPressed(KEY_NSPIRE_V)) return shift ? 'V' : 'v';
    if (isKeyPressed(KEY_NSPIRE_W)) return shift ? 'W' : 'w';
    if (isKeyPressed(KEY_NSPIRE_X)) return shift ? 'X' : 'x';
    if (isKeyPressed(KEY_NSPIRE_Y)) return shift ? 'Y' : 'y';
    if (isKeyPressed(KEY_NSPIRE_Z)) return shift ? 'Z' : 'z';

    if (isKeyPressed(KEY_NSPIRE_0)) return '0';
    if (isKeyPressed(KEY_NSPIRE_1)) return '1';
    if (isKeyPressed(KEY_NSPIRE_2)) return '2';
    if (isKeyPressed(KEY_NSPIRE_3)) return '3';
    if (isKeyPressed(KEY_NSPIRE_4)) return '4';
    if (isKeyPressed(KEY_NSPIRE_5)) return '5';
    if (isKeyPressed(KEY_NSPIRE_6)) return '6';
    if (isKeyPressed(KEY_NSPIRE_7)) return '7';
    if (isKeyPressed(KEY_NSPIRE_8)) return '8';
    if (isKeyPressed(KEY_NSPIRE_9)) return '9';

    if (isKeyPressed(KEY_NSPIRE_SPACE))      return shift ? '_' : ' ';
    if (isKeyPressed(KEY_NSPIRE_COMMA))      return shift ? ';' : ',';
    if (isKeyPressed(KEY_NSPIRE_PERIOD))     return shift ? ':' : '.';
    if (isKeyPressed(KEY_NSPIRE_COLON))      return ':';
    if (isKeyPressed(KEY_NSPIRE_LP))         return ctrl ? ']' : (shift ? '[' : '(');
    if (isKeyPressed(KEY_NSPIRE_RP))         return ctrl ? '}' : (shift ? '{' : ')');
    if (isKeyPressed(KEY_NSPIRE_DIVIDE))     return ctrl ? 0 : (shift ? '\\' : '/');
    if (isKeyPressed(KEY_NSPIRE_MULTIPLY))   return shift ? '"' : '*';
    if (isKeyPressed(KEY_NSPIRE_MINUS))      return ctrl ? '_' : (shift ? '<' : '-');
    if (isKeyPressed(KEY_NSPIRE_NEGATIVE))   return shift ? '_' : '-';
    if (isKeyPressed(KEY_NSPIRE_PLUS))       return shift ? '>' : '+';
    if (isKeyPressed(KEY_NSPIRE_EQU))        return shift ? '|' : '=';
    if (isKeyPressed(KEY_NSPIRE_LTHAN))      return '<';
    if (isKeyPressed(KEY_NSPIRE_GTHAN))      return '>';
    if (isKeyPressed(KEY_NSPIRE_QUOTE))      return '"';
    if (isKeyPressed(KEY_NSPIRE_APOSTROPHE)) return '\'';
    if (isKeyPressed(KEY_NSPIRE_QUES))       return shift ? '!' : '?';
    if (isKeyPressed(KEY_NSPIRE_QUESEXCL))   return shift ? '!' : '?';
    if (isKeyPressed(KEY_NSPIRE_BAR))        return '|';
    if (isKeyPressed(KEY_NSPIRE_EXP))        return '^';
    if (isKeyPressed(KEY_NSPIRE_EE))         return ctrl ? '@' : (shift ? '%' : '&');
    if (isKeyPressed(KEY_NSPIRE_DEL))        return '\b';
    return 0;
}

void ui_insert_text(UIState *ui, const char *text, int cursor_offset) {
    if (!ui || !text) {
        return;
    }
    int pos = ui->input_cursor;
    if (pos < 0) pos = 0;
    if (pos > ui->input_len) pos = ui->input_len;

    int n = (int)strlen(text);
    int avail = (UI_INPUT_CAP - 1) - ui->input_len;
    if (n > avail) {
        n = avail;
    }
    if (n > 0) {
        memmove(&ui->input[pos + n], &ui->input[pos], (size_t)(ui->input_len - pos + 1));
        memcpy(&ui->input[pos], text, (size_t)n);
        ui->input_len += n;
    }
    if (cursor_offset >= 0 && cursor_offset <= n) {
        ui->input_cursor = pos + cursor_offset;
    } else {
        ui->input_cursor = pos + n;
    }
}

void ui_select_menu_item(UIState *ui, int idx, UIAction *out_act) {
    if (out_act) {
        *out_act = UI_ACT_NONE;
    }
    if (!ui || idx < 0 || idx >= UI_MENU_ITEMS) {
        return;
    }
    const MenuItem *item = &(ui->is_fr ? MENU_FR : MENU_EN)[idx];
    if (item->insert_text != NULL) {
        ui_insert_text(ui, item->insert_text, item->cursor_offset);
    } else if (item->toggle_var) {
        ui->show_calc_drawer = !ui->show_calc_drawer;
    } else if (out_act) {
        *out_act = item->action;
    }
}

/* Poll TI-Nspire keys, handle edge-triggered shortcuts (VAR/MENU/TAB/DOC/trig/math/ESC) and repeat. */
UIAction ui_poll_input(UIState *ui, char *out_prompt, size_t out_cap) {
    static int prev_var = 0, prev_menu = 0, prev_tab = 0, prev_doc = 0;
    static int prev_esc = 0, prev_enter = 0, prev_click = 0;
    static int prev_up = 0, prev_down = 0, prev_left = 0, prev_right = 0;
    static int prev_trig = 0, prev_cat = 0, prev_pi = 0;
    static int prev_eexp = 0, prev_tenx = 0, prev_squ = 0;
    static int prev_ii = 0, prev_cdiv = 0, prev_frac = 0;
    static int wait_div_release = 0;
    static int prev_char = 0;
    static int hold_ticks = 0;

    int cur_shift = isKeyPressed(KEY_NSPIRE_SHIFT) ? 1 : 0;
    int cur_ctrl = isKeyPressed(KEY_NSPIRE_CTRL) ? 1 : 0;
    int mod_changed = (cur_shift != ui->shift_held) || (cur_ctrl != ui->ctrl_held);
    ui->shift_held = cur_shift;
    ui->ctrl_held = cur_ctrl;

    int cur_var = isKeyPressed(KEY_NSPIRE_VAR) ? 1 : 0;
    int cur_menu = isKeyPressed(KEY_NSPIRE_MENU) ? 1 : 0;
    int cur_tab = isKeyPressed(KEY_NSPIRE_TAB) ? 1 : 0;
    int cur_doc = isKeyPressed(KEY_NSPIRE_DOC) ? 1 : 0;
    int cur_esc = isKeyPressed(KEY_NSPIRE_ESC) ? 1 : 0;
    int cur_enter = (isKeyPressed(KEY_NSPIRE_ENTER) || isKeyPressed(KEY_NSPIRE_RET)) ? 1 : 0;
    int cur_click = isKeyPressed(KEY_NSPIRE_CLICK) ? 1 : 0;
    int cur_up = isKeyPressed(KEY_NSPIRE_UP) ? 1 : 0;
    int cur_down = isKeyPressed(KEY_NSPIRE_DOWN) ? 1 : 0;
    int cur_left = isKeyPressed(KEY_NSPIRE_LEFT) ? 1 : 0;
    int cur_right = isKeyPressed(KEY_NSPIRE_RIGHT) ? 1 : 0;
    int cur_trig = isKeyPressed(KEY_NSPIRE_TRIG) ? 1 : 0;
    int cur_cat = isKeyPressed(KEY_NSPIRE_CAT) ? 1 : 0;
    int cur_pi = isKeyPressed(KEY_NSPIRE_PI) ? 1 : 0;
    int cur_eexp = isKeyPressed(KEY_NSPIRE_eEXP) ? 1 : 0;
    int cur_tenx = isKeyPressed(KEY_NSPIRE_TENX) ? 1 : 0;
    int cur_squ = isKeyPressed(KEY_NSPIRE_SQU) ? 1 : 0;
    int cur_ii = isKeyPressed(KEY_NSPIRE_II) ? 1 : 0;
    int raw_div = isKeyPressed(KEY_NSPIRE_DIVIDE) ? 1 : 0;
    int cur_cdiv = (cur_ctrl && raw_div) ? 1 : 0;
    int cur_frac = isKeyPressed(KEY_NSPIRE_FRAC) ? 1 : 0;
    if (!raw_div) {
        wait_div_release = 0;
    }
    int cur_char = poll_ascii_char(cur_shift, cur_ctrl);
    if (wait_div_release && raw_div) {
        cur_char = 0;
    }

    int dirty = mod_changed;
    UIAction act = UI_ACT_NONE;

    if (cur_var && !prev_var) {
        ui->show_calc_drawer = !ui->show_calc_drawer;
        dirty = 1;
    }

    if (cur_menu && !prev_menu) {
        ui->menu_open = !ui->menu_open;
        if (ui->menu_open) {
            ui->popup_mode = UI_POPUP_NONE;
        }
        dirty = 1;
    }

    if (cur_tab && !prev_tab && !ui->menu_open && ui->popup_mode == UI_POPUP_NONE) {
        act = UI_ACT_SWITCH_LANG;
    }

    if (cur_doc && !prev_doc && !ui->menu_open &&
        ui->popup_mode == UI_POPUP_NONE && act == UI_ACT_NONE) {
        act = UI_ACT_CLEAR;
    }

    if (cur_esc && !prev_esc) {
        if (ui->menu_open) {
            ui->menu_open = 0;
            dirty = 1;
        } else if (ui->popup_mode != UI_POPUP_NONE) {
            ui->popup_mode = UI_POPUP_NONE;
            ui->popup_sel = 0;
            dirty = 1;
        } else if (ui->input_len > 0) {
            ui->input_len = 0;
            ui->input_cursor = 0;
            ui->input[0] = '\0';
            dirty = 1;
        }
    }

    if (ui->menu_open) {
        if (cur_up && !prev_up) {
            ui->menu_sel = (ui->menu_sel + UI_MENU_ITEMS - 1) % UI_MENU_ITEMS;
            dirty = 1;
        } else if (cur_down && !prev_down) {
            ui->menu_sel = (ui->menu_sel + 1) % UI_MENU_ITEMS;
            dirty = 1;
        } else if ((cur_enter && !prev_enter) || (cur_click && !prev_click)) {
            int sel = ui->menu_sel;
            ui->menu_open = 0;
            ui_select_menu_item(ui, sel, &act);
            dirty = 1;
        }
    } else if (ui->popup_mode != UI_POPUP_NONE) {
        if (cur_trig && !prev_trig && ui->popup_mode == UI_POPUP_TRIG) {
            ui_open_popup(ui, UI_POPUP_NONE);
            dirty = 1;
        } else if (cur_cat && !prev_cat && ui->popup_mode == UI_POPUP_CAS) {
            ui_open_popup(ui, UI_POPUP_NONE);
            dirty = 1;
        } else if (cur_pi && !prev_pi && cur_ctrl && ui->popup_mode == UI_POPUP_CONST) {
            ui_open_popup(ui, UI_POPUP_NONE);
            dirty = 1;
        } else if (cur_left && !prev_left) {
            ui_popup_move(ui, -1, 0);
            dirty = 1;
        } else if (cur_right && !prev_right) {
            ui_popup_move(ui, 1, 0);
            dirty = 1;
        } else if (cur_up && !prev_up) {
            ui_popup_move(ui, 0, -1);
            dirty = 1;
        } else if (cur_down && !prev_down) {
            ui_popup_move(ui, 0, 1);
            dirty = 1;
        } else if ((cur_enter && !prev_enter) || (cur_click && !prev_click)) {
            ui_popup_confirm(ui);
            dirty = 1;
        }
    } else {
        /* Dedicated Scratchpad math buttons & Ctrl combos */
        if (cur_trig && !prev_trig) {
            ui_open_popup(ui, UI_POPUP_TRIG);
            dirty = 1;
        } else if (cur_cat && !prev_cat) {
            ui_open_popup(ui, UI_POPUP_CAS);
            dirty = 1;
        } else if (cur_pi && !prev_pi) {
            if (cur_ctrl) {
                ui_open_popup(ui, UI_POPUP_CONST);
            } else {
                ui_insert_text(ui, "pi", -1);
            }
            dirty = 1;
        } else if (cur_eexp && !prev_eexp) {
            ui_insert_text(ui, cur_ctrl ? "ln(" : (cur_shift ? "e^" : "exp("), -1);
            dirty = 1;
        } else if (cur_tenx && !prev_tenx) {
            ui_insert_text(ui, cur_ctrl ? "log(" : "10^", -1);
            dirty = 1;
        } else if (cur_squ && !prev_squ) {
            ui_insert_text(ui, cur_ctrl ? "sqrt(" : "^2", -1);
            dirty = 1;
        } else if (cur_ii && !prev_ii) {
            ui_insert_text(ui, "i", -1);
            dirty = 1;
        } else if ((cur_cdiv && !prev_cdiv) || (cur_frac && !prev_frac)) {
            if (cur_cdiv) {
                wait_div_release = 1;
            }
            ui_insert_text(ui, "()/()", 1);
            dirty = 1;
        }

        if (cur_up) {
            if (!prev_up || hold_ticks > 14) {
                ui->scroll_y -= 24;
                if (ui->scroll_y < 0) ui->scroll_y = 0;
                ui->auto_scroll = (ui->scroll_y >= ui->max_scroll) ? 1 : 0;
                dirty = 1;
            }
        } else if (cur_down) {
            if (!prev_down || hold_ticks > 14) {
                ui->scroll_y += 24;
                if (ui->scroll_y >= ui->max_scroll) {
                    ui->scroll_y = ui->max_scroll;
                    ui->auto_scroll = 1;
                }
                dirty = 1;
            }
        }

        if (cur_left) {
            if ((!prev_left || (hold_ticks >= 14 && (hold_ticks % 2) == 0)) &&
                ui->input_cursor > 0) {
                ui->input_cursor--;
                dirty = 1;
            }
        } else if (cur_right) {
            if ((!prev_right || (hold_ticks >= 14 && (hold_ticks % 2) == 0)) &&
                ui->input_cursor < ui->input_len) {
                ui->input_cursor++;
                dirty = 1;
            }
        }

        if (cur_enter && !prev_enter && ui->input_len > 0) {
            snprintf(out_prompt, out_cap, "%s", ui->input);
            ui->input_len = 0;
            ui->input_cursor = 0;
            ui->input[0] = '\0';
            act = UI_ACT_SUBMIT;
            dirty = 1;
        }

        if (cur_char != 0) {
            int fire = (cur_char != prev_char) ||
                       (hold_ticks >= 18 && ((hold_ticks - 18) % 3) == 0);
            if (fire) {
                if (cur_char == '\b') {
                    if (ui->input_cursor > 0) {
                        int cpos = ui->input_cursor;
                        memmove(&ui->input[cpos - 1], &ui->input[cpos],
                                (size_t)(ui->input_len - cpos + 1));
                        ui->input_cursor--;
                        ui->input_len--;
                        dirty = 1;
                    }
                } else if (ui->input_len + 1 < UI_INPUT_CAP) {
                    int cpos = ui->input_cursor;
                    if (cpos < 0) cpos = 0;
                    if (cpos > ui->input_len) cpos = ui->input_len;
                    memmove(&ui->input[cpos + 1], &ui->input[cpos],
                            (size_t)(ui->input_len - cpos + 1));
                    ui->input[cpos] = (char)cur_char;
                    ui->input_cursor = cpos + 1;
                    ui->input_len++;
                    dirty = 1;
                }
            }
        }
    }

    if ((cur_char == prev_char && cur_char != 0) ||
        (cur_up && prev_up) || (cur_down && prev_down) ||
        (cur_left && prev_left) || (cur_right && prev_right)) {
        hold_ticks++;
    } else {
        hold_ticks = 0;
    }

    prev_var = cur_var;
    prev_menu = cur_menu;
    prev_tab = cur_tab;
    prev_doc = cur_doc;
    prev_esc = cur_esc;
    prev_enter = cur_enter;
    prev_click = cur_click;
    prev_up = cur_up;
    prev_down = cur_down;
    prev_left = cur_left;
    prev_right = cur_right;
    prev_trig = cur_trig;
    prev_cat = cur_cat;
    prev_pi = cur_pi;
    prev_eexp = cur_eexp;
    prev_tenx = cur_tenx;
    prev_squ = cur_squ;
    prev_ii = cur_ii;
    prev_cdiv = cur_cdiv;
    prev_frac = cur_frac;
    prev_char = cur_char;

    if (dirty && act == UI_ACT_NONE) {
        ui_render(ui);
    }

    msleep(15);
    return act;
}

/* Non-blocking keypad poll invoked between forward() tokens: returns 1 if ESC is pressed. */
int ui_check_gen_keys(UIState *ui) {
    static int prev_var = 0;
    if (isKeyPressed(KEY_NSPIRE_ESC)) {
        return 1;
    }
    int cur_var = isKeyPressed(KEY_NSPIRE_VAR) ? 1 : 0;
    int dirty = 0;
    if (cur_var && !prev_var) {
        ui->show_calc_drawer = !ui->show_calc_drawer;
        dirty = 1;
    }
    prev_var = cur_var;

    if (isKeyPressed(KEY_NSPIRE_UP)) {
        ui->scroll_y -= 20;
        if (ui->scroll_y < 0) ui->scroll_y = 0;
        ui->auto_scroll = (ui->scroll_y >= ui->max_scroll) ? 1 : 0;
        dirty = 1;
    } else if (isKeyPressed(KEY_NSPIRE_DOWN)) {
        ui->scroll_y += 20;
        if (ui->scroll_y >= ui->max_scroll) {
            ui->scroll_y = ui->max_scroll;
            ui->auto_scroll = 1;
        }
        dirty = 1;
    }
    if (dirty) {
        ui_render(ui);
    }
    return 0;
}

void ui_wait_any_key(void) {
    wait_no_key_pressed();
    wait_key_pressed();
    wait_no_key_pressed();
}
