/*
 * nAI v2.3 — Native TI-Nspire 320x240 RGB565 Notebook UI
 * Adapted from heydamir/unslop (CC BY 4.0) — Graphite + Instrument Teal
 *
 * Renders via libndls lcd_init(SCR_320x240_565) + lcd_blit(fb, SCR_320x240_565).
 * Features:
 *   - Strict Graphite neutral ramp + single Instrument Teal accent on 4px grid
 *   - Persistent 24px top tab bar: Chat | Plot | Notes | Tools (Ctrl+</>, Ctrl+1..4)
 *   - Borderless Jupyter/Scratchpad notebook cells (In[n] / Out[n]) with
 *     proportional sans prose and monospace math/pills/drawers/keycaps
 *   - Full-screen Plot tab with numeric ticks, dashed f'(x), pan, zoom & root HUD
 *   - Notes tab (scrollable saved notes) & Tools tab (aligned launcher + HW bar)
 */

#include "ui.h"
#include "cas_bridge.h"

#include <ctype.h>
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

/* Extended 5x7 bitmaps for 0x80..0x99 (TI-Nspire math symbols & French accents). */
static const uint8_t FONT_EXT[26][5] = {
    {0x10, 0x60, 0x1C, 0x03, 0x01}, /* 0x80 sqrt */
    {0x04, 0x7C, 0x04, 0x7C, 0x44}, /* 0x81 pi */
    {0x4E, 0x71, 0x01, 0x71, 0x4E}, /* 0x82 Omega */
    {0x06, 0x09, 0x09, 0x06, 0x00}, /* 0x83 deg */
    {0x3E, 0x49, 0x49, 0x49, 0x3E}, /* 0x84 theta */
    {0x22, 0x14, 0x08, 0x14, 0x22}, /* 0x85 times */
    {0x08, 0x08, 0x2A, 0x08, 0x08}, /* 0x86 div */
    {0x44, 0x44, 0x5F, 0x44, 0x44}, /* 0x87 +/- */
    {0x40, 0x44, 0x4A, 0x51, 0x40}, /* 0x88 <= */
    {0x40, 0x51, 0x4A, 0x44, 0x40}, /* 0x89 >= */
    {0x54, 0x34, 0x1C, 0x16, 0x15}, /* 0x8A != */
    {0x18, 0x24, 0x18, 0x24, 0x18}, /* 0x8B inf */
    {0x12, 0x19, 0x15, 0x12, 0x00}, /* 0x8C ^2 */
    {0x11, 0x15, 0x15, 0x0A, 0x00}, /* 0x8D ^3 */
    {0x00, 0x18, 0x18, 0x00, 0x00}, /* 0x8E cdot */
    {0x08, 0x08, 0x2A, 0x1C, 0x08}, /* 0x8F -> */
    {0x38, 0x54, 0x56, 0x55, 0x18}, /* 0x90 e acute */
    {0x38, 0x55, 0x56, 0x54, 0x18}, /* 0x91 e grave */
    {0x38, 0x56, 0x55, 0x56, 0x18}, /* 0x92 e circ */
    {0x20, 0x55, 0x56, 0x54, 0x78}, /* 0x93 a grave */
    {0x20, 0x56, 0x55, 0x56, 0x78}, /* 0x94 a circ */
    {0x0C, 0x52, 0x72, 0x12, 0x00}, /* 0x95 c cedilla */
    {0x38, 0x41, 0x42, 0x20, 0x78}, /* 0x96 u grave */
    {0x38, 0x42, 0x41, 0x22, 0x78}, /* 0x97 u circ */
    {0x00, 0x42, 0x79, 0x42, 0x00}, /* 0x98 i circ */
    {0x38, 0x46, 0x45, 0x46, 0x38}  /* 0x99 o circ */
};

/* Decode UTF-8 multi-byte sequence into single-byte glyph (0x80..0x99 or ASCII fallback). */
static unsigned char decode_utf8_glyph(const unsigned char *s, int *consumed) {
    if (!s || s[0] == '\0') {
        if (consumed) *consumed = 0;
        return 0;
    }
    if (s[0] < 0x80) {
        if (consumed) *consumed = 1;
        return s[0];
    }
    if (s[0] <= 0xBF) {
        if (consumed) *consumed = 1;
        return 0;
    }
    if (s[0] >= 0xC2 && s[0] <= 0xDF && (s[1] & 0xC0) == 0x80) {
        if (consumed) *consumed = 2;
        uint16_t cp = (uint16_t)(((s[0] & 0x1Fu) << 6) | (s[1] & 0x3Fu));
        switch (cp) {
            case 0x00B0: return UI_GLYPH_DEG;   /* degree */
            case 0x00B1: return UI_GLYPH_PM;    /* plus-minus */
            case 0x00B2: return UI_GLYPH_SUP2;  /* superscript 2 */
            case 0x00B3: return UI_GLYPH_SUP3;  /* superscript 3 */
            case 0x00B5: return 'u';            /* micro sign */
            case 0x00B7: return UI_GLYPH_DOT;   /* middle dot */
            case 0x00D7: return UI_GLYPH_TIMES; /* multiplication sign */
            case 0x00F7: return UI_GLYPH_DIV;   /* division sign */
            case 0x00C0:
            case 0x00C2: return 'A';
            case 0x00C7: return 'C';
            case 0x00C8:
            case 0x00C9:
            case 0x00CA: return 'E';
            case 0x00CE: return 'I';
            case 0x00D4: return 'O';
            case 0x00D9:
            case 0x00DB: return 'U';
            case 0x00E0: return UI_GLYPH_AG;
            case 0x00E2: return UI_GLYPH_AC;
            case 0x00E7: return UI_GLYPH_CC;
            case 0x00E8: return UI_GLYPH_EG;
            case 0x00E9: return UI_GLYPH_EA;
            case 0x00EA: return UI_GLYPH_EC;
            case 0x00EE: return UI_GLYPH_IC;
            case 0x00F4: return UI_GLYPH_OC;
            case 0x00F9: return UI_GLYPH_UG;
            case 0x00FB: return UI_GLYPH_UC;
            case 0x03A9: return UI_GLYPH_OHM;   /* Greek Omega */
            case 0x03B8: return UI_GLYPH_THETA; /* Greek theta */
            case 0x03BC: return 'u';            /* Greek mu */
            case 0x03C0: return UI_GLYPH_PI;    /* Greek pi */
            default: return 0;
        }
    }
    if (s[0] >= 0xE0 && s[0] <= 0xEF &&
        (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80) {
        if (consumed) *consumed = 3;
        uint16_t cp = (uint16_t)(((s[0] & 0x0Fu) << 12) |
                                 ((s[1] & 0x3Fu) << 6) |
                                 (s[2] & 0x3Fu));
        switch (cp) {
            case 0x2013:
            case 0x2014:
            case 0x2212: return '-';            /* dashes / minus */
            case 0x2019: return '\'';           /* right single quote */
            case 0x2022: return UI_GLYPH_DOT;   /* bullet */
            case 0x2126: return UI_GLYPH_OHM;   /* Ohm sign */
            case 0x2192: return UI_GLYPH_ARROW; /* right arrow */
            case 0x221A: return UI_GLYPH_SQRT;  /* square root */
            case 0x221E: return UI_GLYPH_INF;   /* infinity */
            case 0x2260: return UI_GLYPH_NE;    /* not equal */
            case 0x2264: return UI_GLYPH_LE;    /* less or equal */
            case 0x2265: return UI_GLYPH_GE;    /* greater or equal */
            default: return 0;
        }
    }
    if (s[0] >= 0xF0 && s[0] <= 0xF7 &&
        (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80 && (s[3] & 0xC0) == 0x80) {
        if (consumed) *consumed = 4;
        return 0;
    }
    if (consumed) *consumed = 1;
    return 0;
}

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
    const uint8_t *glyph = NULL;
    if (uc >= 0x20 && uc <= 0x7E) {
        glyph = FONT5X7[uc - 0x20];
    } else if (uc >= UI_GLYPH_FIRST && uc <= UI_GLYPH_LAST) {
        glyph = FONT_EXT[uc - UI_GLYPH_FIRST];
    } else {
        return;
    }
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

static int text_display_len(const char *s) {
    if (!s) return 0;
    int len = 0;
    const unsigned char *p = (const unsigned char *)s;
    while (*p != '\0') {
        if (*p >= 0xC2) {
            int cons = 1;
            unsigned char g = decode_utf8_glyph(p, &cons);
            if (g != 0) len++;
            p += (cons > 0) ? cons : 1;
        } else {
            len++;
            p++;
        }
    }
    return len;
}

static void draw_text(uint16_t *fb, int x, int y, const char *s, uint16_t col,
                      int clip_y0, int clip_y1) {
    int cx = x;
    const unsigned char *p = (const unsigned char *)s;
    while (*p != '\0') {
        if (*p >= 0xC2) {
            int cons = 1;
            unsigned char g = decode_utf8_glyph(p, &cons);
            if (g != 0) {
                draw_char(fb, cx, y, (char)g, col, clip_y0, clip_y1);
                cx += FONT_CELL_W;
            }
            p += (cons > 0) ? cons : 1;
        } else {
            draw_char(fb, cx, y, (char)*p, col, clip_y0, clip_y1);
            cx += FONT_CELL_W;
            p++;
        }
    }
}

/* =========================================================================
 * Proportional Sans + Bold Bitmap Renderer (Zero Extra Font Tables)
 * ========================================================================= */

static const uint8_t *lookup_glyph(unsigned char uc) {
    if (uc >= 0x20u && uc <= 0x7Eu) {
        return FONT5X7[uc - 0x20u];
    }
    if (uc >= UI_GLYPH_FIRST && uc <= UI_GLYPH_LAST) {
        return FONT_EXT[uc - UI_GLYPH_FIRST];
    }
    return NULL;
}

static void glyph_prop_bounds(unsigned char uc, int *out_c0, int *out_adv) {
    if (uc == ' ') {
        *out_c0 = 0;
        *out_adv = 3;
        return;
    }
    const uint8_t *g = lookup_glyph(uc);
    if (!g) {
        *out_c0 = 0;
        *out_adv = 0;
        return;
    }
    int c0 = 0;
    while (c0 < 5 && g[c0] == 0) c0++;
    if (c0 >= 5) {
        *out_c0 = 0;
        *out_adv = 3;
        return;
    }
    int c1 = 4;
    while (c1 > c0 && g[c1] == 0) c1--;
    int w = (c1 - c0 + 1) + 1; /* tight ink width + 1px sidebearing */
    if (w < 2) w = 2;
    *out_c0 = c0;
    *out_adv = w;
}

static int char_prop_adv(unsigned char uc, int bold) {
    int c0 = 0, adv = 0;
    glyph_prop_bounds(uc, &c0, &adv);
    if (adv == 0) return 0;
    return (bold && uc != ' ') ? (adv + 1) : adv;
}

static int draw_char_prop(uint16_t *fb, int x, int y, unsigned char uc,
                          uint16_t col, int bold, int clip_y0, int clip_y1) {
    int c0 = 0, adv = 0;
    glyph_prop_bounds(uc, &c0, &adv);
    if (adv == 0) return 0;
    if (uc == ' ') return adv;

    const uint8_t *g = lookup_glyph(uc);
    if (!g) return adv;
    int ink_w = adv - 1;
    for (int i = 0; i < ink_w && (c0 + i) < 5; i++) {
        uint8_t bits = g[c0 + i];
        int px = x + i;
        for (int row_i = 0; row_i < 7; row_i++) {
            if (bits & (1u << row_i)) {
                int py = y + row_i;
                if (py >= clip_y0 && py < clip_y1) {
                    if (px >= 0 && px < LCD_W) {
                        fb[py * LCD_W + px] = col;
                    }
                    if (bold && px + 1 >= 0 && px + 1 < LCD_W) {
                        fb[py * LCD_W + px + 1] = col;
                    }
                }
            }
        }
    }
    return bold ? (adv + 1) : adv;
}

static int text_prop_width(const char *s, int bold) {
    if (!s) return 0;
    int w = 0;
    const unsigned char *p = (const unsigned char *)s;
    while (*p != '\0') {
        if (*p >= 0xC2u) {
            int cons = 1;
            unsigned char g = decode_utf8_glyph(p, &cons);
            if (g != 0) w += char_prop_adv(g, bold);
            p += (cons > 0) ? cons : 1;
        } else {
            w += char_prop_adv(*p, bold);
            p++;
        }
    }
    return w;
}

static void draw_text_prop(uint16_t *fb, int x, int y, const char *s,
                           uint16_t col, int bold, int clip_y0, int clip_y1) {
    if (!s) return;
    int cx = x;
    const unsigned char *p = (const unsigned char *)s;
    while (*p != '\0') {
        if (*p >= 0xC2u) {
            int cons = 1;
            unsigned char g = decode_utf8_glyph(p, &cons);
            if (g != 0) {
                cx += draw_char_prop(fb, cx, y, g, col, bold, clip_y0, clip_y1);
            }
            p += (cons > 0) ? cons : 1;
        } else {
            cx += draw_char_prop(fb, cx, y, *p, col, bold, clip_y0, clip_y1);
            p++;
        }
    }
}

/* Draw a crisp 9x8 monochrome pixel-art icon for the persistent top tab bar. */
static void draw_tab_icon(uint16_t *fb, UITab tab, int x, int y, uint16_t col,
                          int clip_y0, int clip_y1) {
    if (tab == UI_TAB_CHAT) {
        fill_span(fb, y,     x + 1, x + 7, col, clip_y0, clip_y1);
        fill_span(fb, y + 5, x + 1, x + 7, col, clip_y0, clip_y1);
        fill_rect(fb, x,     y + 1, 1, 4, col, clip_y0, clip_y1);
        fill_rect(fb, x + 8, y + 1, 1, 4, col, clip_y0, clip_y1);
        fill_rect(fb, x + 2, y + 6, 2, 1, col, clip_y0, clip_y1);
        fill_rect(fb, x + 2, y + 7, 1, 1, col, clip_y0, clip_y1);
    } else if (tab == UI_TAB_PLOT) {
        fill_rect(fb, x, y, 1, 8, col, clip_y0, clip_y1);
        fill_span(fb, y + 7, x, x + 8, col, clip_y0, clip_y1);
        /* tiny curve */
        fill_rect(fb, x + 2, y + 5, 1, 1, col, clip_y0, clip_y1);
        fill_rect(fb, x + 3, y + 4, 1, 1, col, clip_y0, clip_y1);
        fill_rect(fb, x + 4, y + 2, 1, 2, col, clip_y0, clip_y1);
        fill_rect(fb, x + 5, y + 3, 1, 2, col, clip_y0, clip_y1);
        fill_rect(fb, x + 6, y + 4, 1, 1, col, clip_y0, clip_y1);
        fill_rect(fb, x + 7, y + 2, 1, 2, col, clip_y0, clip_y1);
        fill_rect(fb, x + 8, y + 1, 1, 1, col, clip_y0, clip_y1);
    } else if (tab == UI_TAB_NOTES) {
        fill_span(fb, y,     x + 1, x + 7, col, clip_y0, clip_y1);
        fill_span(fb, y + 7, x + 1, x + 7, col, clip_y0, clip_y1);
        fill_rect(fb, x + 1, y + 1, 1, 6, col, clip_y0, clip_y1);
        fill_rect(fb, x + 7, y + 1, 1, 6, col, clip_y0, clip_y1);
        fill_span(fb, y + 2, x + 3, x + 5, col, clip_y0, clip_y1);
        fill_span(fb, y + 4, x + 3, x + 5, col, clip_y0, clip_y1);
    } else {
        /* 2x2 grid icon for Tools */
        fill_rect(fb, x + 1, y + 1, 3, 3, col, clip_y0, clip_y1);
        fill_rect(fb, x + 5, y + 1, 3, 3, col, clip_y0, clip_y1);
        fill_rect(fb, x + 1, y + 5, 3, 3, col, clip_y0, clip_y1);
        fill_rect(fb, x + 5, y + 5, 3, 3, col, clip_y0, clip_y1);
    }
}

/* Signature monospace keycap primitive (`VAR`, `DOC`, `D`, `ESC`, etc.). */
static int draw_keycap(uint16_t *fb, int x, int y, const char *label,
                       int clip_y0, int clip_y1) {
    int tw = text_display_len(label) * FONT_CELL_W;
    int kw = tw + 6;
    draw_round_rect(fb, x, y, kw, 13, 2, COL_RAISED, COL_HAIRLINE, clip_y0, clip_y1);
    draw_text(fb, x + 3, y + 3, label, COL_TEXT_SEC, clip_y0, clip_y1);
    return kw;
}

/* =========================================================================
 * Public State Helpers
 * ========================================================================= */

int ui_init(UIState *ui) {
    memset(ui, 0, sizeof(*ui));
    ui->auto_scroll = 1;
    ui->active_tab = UI_TAB_CHAT;
    ui->focus_msg_idx = -1;
    ui->reply_msg_idx = -1;
    ui->reply_cell_num = 0;
    snprintf(ui->lang_badge, sizeof(ui->lang_badge), "EN");
    snprintf(ui->status_text, sizeof(ui->status_text), "--.-M");
    snprintf(ui->hw_info, sizeof(ui->hw_info), "CX II-T 396 MHz . NSQ4 . RAM");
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
                    COL_CARD, COL_HAIRLINE, 0, LCD_H);
    draw_round_rect(ui->fb, 32, 60, 44, 16, 2,
                    COL_ACCENT_BG, COL_ACCENT, 0, LCD_H);
    draw_text(ui->fb, 45, 65, "nAI", COL_ACCENT, 0, LCD_H);
    draw_text_prop(ui->fb, 84, 65, title ? title : "v2.3 Graphite", COL_TEXT, 1, 0, LCD_H);
    fill_rect(ui->fb, 32, 84, 256, 1, COL_HAIRLINE, 0, LCD_H);

    if (line1) draw_text_prop(ui->fb, 32, 98, line1, COL_TEXT_SEC, 0, 0, LCD_H);
    if (line2) draw_text_prop(ui->fb, 32, 114, line2, COL_TEXT_MUTED, 0, 0, LCD_H);
    if (line3) draw_text_prop(ui->fb, 32, 134, line3, COL_ACCENT, 0, 0, LCD_H);

    int kx = 32;
    kx += draw_keycap(ui->fb, kx, 166, "^</>", 0, LCD_H) + 4;
    draw_text_prop(ui->fb, kx, 169, "Tabs", COL_TEXT_MUTED, 0, 0, LCD_H);
    kx += text_prop_width("Tabs", 0) + 10;
    kx += draw_keycap(ui->fb, kx, 166, "VAR", 0, LCD_H) + 4;
    draw_text_prop(ui->fb, kx, 169, "Calc", COL_TEXT_MUTED, 0, 0, LCD_H);
    kx += text_prop_width("Calc", 0) + 10;
    kx += draw_keycap(ui->fb, kx, 166, "TAB", 0, LCD_H) + 4;
    draw_text_prop(ui->fb, kx, 169, "EN/FR", COL_TEXT_MUTED, 0, 0, LCD_H);
    lcd_blit(ui->fb, SCR_320x240_565);
}

void ui_set_lang(UIState *ui, const char *badge, int is_fr) {
    snprintf(ui->lang_badge, sizeof(ui->lang_badge), "%s", badge ? badge : "EN");
    ui->is_fr = is_fr ? 1 : 0;
}

void ui_set_status(UIState *ui, const char *status) {
    snprintf(ui->status_text, sizeof(ui->status_text), "%s", status ? status : "");
}

void ui_set_hw_info(UIState *ui, const char *info) {
    snprintf(ui->hw_info, sizeof(ui->hw_info), "%.63s", info ? info : "");
}

void ui_clear_reply_pin(UIState *ui) {
    if (!ui) return;
    ui->reply_msg_idx = -1;
    ui->reply_cell_num = 0;
    ui->focus_msg_idx = -1;
}

void ui_clear_msgs(UIState *ui) {
    ui->msg_count = 0;
    ui->scroll_y = 0;
    ui->max_scroll = 0;
    ui->auto_scroll = 1;
    ui_clear_reply_pin(ui);
}

int ui_add_msg(UIState *ui, int is_ai, const char *text) {
    if (ui->msg_count >= UI_MAX_MSGS) {
        memmove(&ui->msgs[0], &ui->msgs[1],
                (size_t)(UI_MAX_MSGS - 1) * sizeof(UIMsg));
        ui->msg_count = UI_MAX_MSGS - 1;
        if (ui->focus_msg_idx >= 0) {
            ui->focus_msg_idx--;
        }
        if (ui->reply_msg_idx >= 0) {
            ui->reply_msg_idx--;
            if (ui->reply_msg_idx < 0) {
                ui->reply_cell_num = 0;
            }
        }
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

        if (m->utf8_len > 0) {
            if ((c & 0xC0u) == 0x80u && m->utf8_len < 4) {
                m->utf8_buf[m->utf8_len++] = c;
                int expected = (m->utf8_buf[0] < 0xE0u) ? 2 :
                               ((m->utf8_buf[0] < 0xF0u) ? 3 : 4);
                if (m->utf8_len == expected) {
                    int cons = 0;
                    unsigned char g = decode_utf8_glyph(m->utf8_buf, &cons);
                    m->utf8_len = 0;
                    if (g != 0 && m->text_len + 1 < UI_MSG_MAX_TEXT) {
                        m->text[m->text_len++] = (char)g;
                    }
                }
                continue;
            }
            m->utf8_len = 0;
        }

        if (c >= 0xC2u && c <= 0xF4u) {
            m->utf8_buf[0] = c;
            m->utf8_len = 1;
            continue;
        }
        if (c != '\n' &&
            !(c >= 0x20u && c <= 0x7Eu) &&
            !(c >= UI_GLYPH_FIRST && c <= UI_GLYPH_LAST)) {
            continue;
        }
        if (m->text_len + 1 >= UI_MSG_MAX_TEXT) {
            break;
        }
        m->text[m->text_len++] = (char)c;
    }
    m->text[m->text_len] = '\0';
}

/* =========================================================================
 * TI-Nspire Math Pretty-Printer & Strict ASCII Normalizer
 * ========================================================================= */

static int is_ident_char(char ch) {
    unsigned char uc = (unsigned char)ch;
    return isalnum(uc) || uc == '_';
}

static int ci_starts(const char *s, const char *lit) {
    for (size_t i = 0; lit[i] != '\0'; i++) {
        if (s[i] == '\0' || tolower((unsigned char)s[i]) != tolower((unsigned char)lit[i])) {
            return 0;
        }
    }
    return 1;
}

void ui_pretty_print_math(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t out = 0;
    size_t i = 0;
    while (src[i] != '\0' && out + 1 < cap) {
        unsigned char uc = (unsigned char)src[i];

        if (uc >= 0xC2u) {
            int cons = 1;
            unsigned char g = decode_utf8_glyph((const unsigned char *)(src + i), &cons);
            if (g != 0) {
                dst[out++] = (char)g;
            }
            i += (size_t)((cons > 0) ? cons : 1);
            continue;
        }
        if (uc < 0x20u || (uc >= UI_GLYPH_FIRST && uc <= UI_GLYPH_LAST)) {
            dst[out++] = (char)uc;
            i++;
            continue;
        }

        if (ci_starts(src + i, "sqrt(") && (i == 0 || !is_ident_char(src[i - 1]))) {
            if (out + 2 >= cap) break;
            dst[out++] = (char)UI_GLYPH_SQRT;
            dst[out++] = '(';
            i += 5;
            continue;
        }
        if (ci_starts(src + i, "pi") &&
            (i == 0 || (!isalpha((unsigned char)src[i - 1]) && src[i - 1] != '_')) &&
            !is_ident_char(src[i + 2])) {
            dst[out++] = (char)UI_GLYPH_PI;
            i += 2;
            continue;
        }
        if (src[i] == ' ' && ci_starts(src + i + 1, "ohm")) {
            size_t adv = (tolower((unsigned char)src[i + 4]) == 's') ? 5u : 4u;
            if (!is_ident_char(src[i + adv])) {
                if (out + 2 >= cap) break;
                dst[out++] = ' ';
                dst[out++] = (char)UI_GLYPH_OHM;
                i += adv;
                continue;
            }
        }
        if (src[i] == ' ' && ci_starts(src + i + 1, "deg") && !is_ident_char(src[i + 4])) {
            dst[out++] = (char)UI_GLYPH_DEG;
            i += 4;
            continue;
        }
        if (ci_starts(src + i, "theta") &&
            (i == 0 || !is_ident_char(src[i - 1])) &&
            !is_ident_char(src[i + 5])) {
            dst[out++] = (char)UI_GLYPH_THETA;
            i += 5;
            continue;
        }
        if (ci_starts(src + i, "inf") &&
            (i == 0 || !is_ident_char(src[i - 1])) &&
            !is_ident_char(src[i + 3])) {
            dst[out++] = (char)UI_GLYPH_INF;
            i += 3;
            continue;
        }
        if (src[i] == '^' && src[i + 1] == '2' && !isdigit((unsigned char)src[i + 2])) {
            dst[out++] = (char)UI_GLYPH_SUP2;
            i += 2;
            continue;
        }
        if (src[i] == '^' && src[i + 1] == '3' && !isdigit((unsigned char)src[i + 2])) {
            dst[out++] = (char)UI_GLYPH_SUP3;
            i += 2;
            continue;
        }
        if (src[i] == '<' && src[i + 1] == '=') {
            dst[out++] = (char)UI_GLYPH_LE;
            i += 2;
            continue;
        }
        if (src[i] == '>' && src[i + 1] == '=') {
            dst[out++] = (char)UI_GLYPH_GE;
            i += 2;
            continue;
        }
        if (src[i] == '!' && src[i + 1] == '=') {
            dst[out++] = (char)UI_GLYPH_NE;
            i += 2;
            continue;
        }
        if (src[i] == '+' && src[i + 1] == '/' && src[i + 2] == '-') {
            dst[out++] = (char)UI_GLYPH_PM;
            i += 3;
            continue;
        }
        if (src[i] == '+' && src[i + 1] == '-') {
            dst[out++] = (char)UI_GLYPH_PM;
            i += 2;
            continue;
        }
        if (src[i] == '-' && src[i + 1] == '>') {
            dst[out++] = (char)UI_GLYPH_ARROW;
            i += 2;
            continue;
        }

        dst[out++] = (char)uc;
        i++;
    }
    dst[out] = '\0';
}

static void append_ascii_str(char *dst, size_t *out, size_t cap, const char *s) {
    while (*s != '\0' && *out + 1 < cap) {
        dst[(*out)++] = *s++;
    }
}

void ui_normalize_to_ascii(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t out = 0;
    size_t i = 0;
    while (src[i] != '\0' && out + 1 < cap) {
        unsigned char g = (unsigned char)src[i];
        if (g >= 0xC2u) {
            int cons = 1;
            unsigned char dec = decode_utf8_glyph((const unsigned char *)(src + i), &cons);
            i += (size_t)((cons > 0) ? cons : 1);
            if (dec == 0) {
                continue;
            }
            g = dec;
        } else {
            i++;
        }

        if (g >= UI_GLYPH_FIRST && g <= UI_GLYPH_LAST) {
            switch (g) {
                case UI_GLYPH_SQRT:  append_ascii_str(dst, &out, cap, "sqrt"); break;
                case UI_GLYPH_PI:    append_ascii_str(dst, &out, cap, "pi"); break;
                case UI_GLYPH_OHM:
                    append_ascii_str(dst, &out, cap,
                        (out == 0 || dst[out - 1] == ' ') ? "ohm" : " ohm");
                    break;
                case UI_GLYPH_DEG:
                    append_ascii_str(dst, &out, cap,
                        (out == 0 || dst[out - 1] == ' ') ? "deg" : " deg");
                    break;
                case UI_GLYPH_THETA: append_ascii_str(dst, &out, cap, "theta"); break;
                case UI_GLYPH_TIMES: append_ascii_str(dst, &out, cap, "*"); break;
                case UI_GLYPH_DIV:   append_ascii_str(dst, &out, cap, "/"); break;
                case UI_GLYPH_PM:    append_ascii_str(dst, &out, cap, "+-"); break;
                case UI_GLYPH_LE:    append_ascii_str(dst, &out, cap, "<="); break;
                case UI_GLYPH_GE:    append_ascii_str(dst, &out, cap, ">="); break;
                case UI_GLYPH_NE:    append_ascii_str(dst, &out, cap, "!="); break;
                case UI_GLYPH_INF:   append_ascii_str(dst, &out, cap, "inf"); break;
                case UI_GLYPH_SUP2:  append_ascii_str(dst, &out, cap, "^2"); break;
                case UI_GLYPH_SUP3:  append_ascii_str(dst, &out, cap, "^3"); break;
                case UI_GLYPH_DOT:   append_ascii_str(dst, &out, cap, "*"); break;
                case UI_GLYPH_ARROW: append_ascii_str(dst, &out, cap, "->"); break;
                case UI_GLYPH_EA:
                case UI_GLYPH_EG:
                case UI_GLYPH_EC:    dst[out++] = 'e'; break;
                case UI_GLYPH_AG:
                case UI_GLYPH_AC:    dst[out++] = 'a'; break;
                case UI_GLYPH_CC:    dst[out++] = 'c'; break;
                case UI_GLYPH_UG:
                case UI_GLYPH_UC:    dst[out++] = 'u'; break;
                case UI_GLYPH_IC:    dst[out++] = 'i'; break;
                case UI_GLYPH_OC:    dst[out++] = 'o'; break;
                default: break;
            }
        } else if (g == '\t') {
            dst[out++] = ' ';
        } else if (g == '\n' || (g >= 0x20u && g <= 0x7Eu)) {
            dst[out++] = (char)g;
        }
    }
    dst[out] = '\0';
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

static double eval_deriv_point(const UIPlotViewer *pv, double xv, double dx_pix, int *err) {
    if (pv->deriv_is_sym && pv->deriv_expr[0] != '\0') {
        return nspire_eval_expr(pv->deriv_expr, xv, 1, err);
    }
    double h = (dx_pix > 1e-6) ? (0.5 * dx_pix) : 1e-4;
    if (h > 1e-3) h = 1e-3;
    int e1 = 0, e2 = 0;
    double y1 = nspire_eval_expr(pv->expr, xv + h, 1, &e1);
    double y2 = nspire_eval_expr(pv->expr, xv - h, 1, &e2);
    if (e1 || e2 || !isfinite(y1) || !isfinite(y2)) {
        *err = 1;
        return 0.0;
    }
    *err = 0;
    return (y1 - y2) / (2.0 * h);
}

static int plot_sample_and_scale2(const char *expr1, const char *expr2, int use_deriv_num,
                                  double xmin, double xmax, int n_pts,
                                  double *ys1, uint8_t *val1,
                                  double *ys2, uint8_t *val2,
                                  double *out_ymin, double *out_ymax) {
    if (n_pts < 2 || n_pts > LCD_W) return 0;
    double sorted[LCD_W];
    int n_valid = 0;
    int stride = (expr2 != NULL || use_deriv_num) ? 2 : 1;
    double dx_pix = (xmax - xmin) / (double)(n_pts - 1);
    double h = (dx_pix > 1e-6) ? (0.5 * dx_pix) : 1e-4;
    if (h > 1e-3) h = 1e-3;

    for (int i = 0; i < n_pts; i++) {
        double xv = xmin + dx_pix * (double)i;
        int err = 0;
        double yv = nspire_eval_expr(expr1, xv, 1, &err);
        if (err == 0 && isfinite(yv) && fabs(yv) < 1e6) {
            ys1[i] = yv;
            val1[i] = 1;
            if ((i % stride) == 0 && n_valid < LCD_W) sorted[n_valid++] = yv;
        } else {
            ys1[i] = 0.0;
            val1[i] = 0;
        }
        if (ys2 && val2) {
            if (expr2 && expr2[0] != '\0') {
                int e2 = 0;
                double y2 = nspire_eval_expr(expr2, xv, 1, &e2);
                if (e2 == 0 && isfinite(y2) && fabs(y2) < 1e6) {
                    ys2[i] = y2;
                    val2[i] = 1;
                    if ((i % stride) == 0 && n_valid < LCD_W) sorted[n_valid++] = y2;
                } else {
                    ys2[i] = 0.0;
                    val2[i] = 0;
                }
            } else if (use_deriv_num) {
                int e1 = 0, e2 = 0;
                double yp = nspire_eval_expr(expr1, xv + h, 1, &e1);
                double ym = nspire_eval_expr(expr1, xv - h, 1, &e2);
                double dy = (!e1 && !e2) ? ((yp - ym) / (2.0 * h)) : 0.0;
                if (!e1 && !e2 && isfinite(dy) && fabs(dy) < 1e6) {
                    ys2[i] = dy;
                    val2[i] = 1;
                    if ((i % stride) == 0 && n_valid < LCD_W) sorted[n_valid++] = dy;
                } else {
                    ys2[i] = 0.0;
                    val2[i] = 0;
                }
            } else {
                ys2[i] = 0.0;
                val2[i] = 0;
            }
        }
    }
    if (n_valid < 2) return 0;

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
    *out_ymin = ymin;
    *out_ymax = ymax;
    return 1;
}

static int plot_parse_spec2(const char *spec, char *out_expr1, size_t cap1,
                            char *out_expr2, size_t cap2, int *out_has2,
                            double *out_xmin, double *out_xmax) {
    if (!spec || !out_expr1 || cap1 == 0) return 0;
    if (out_expr2 && cap2 > 0) out_expr2[0] = '\0';
    if (out_has2) *out_has2 = 0;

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

    /* Split optional 2nd curve separated by ';' outside parentheses. */
    char *semi = NULL;
    depth = 0;
    for (char *p = parts[0]; *p != '\0'; p++) {
        if (*p == '(') depth++;
        else if (*p == ')' && depth > 0) depth--;
        else if (*p == ';' && depth == 0) {
            semi = p;
            break;
        }
    }
    if (semi != NULL) {
        *semi = '\0';
        char *e2 = semi + 1;
        plot_trim(parts[0]);
        plot_trim(e2);
        if (parts[0][0] == '\0') return 0;
        if (e2[0] != '\0' && out_expr2 && cap2 > 0) {
            snprintf(out_expr2, cap2, "%.71s", e2);
            if (out_has2) *out_has2 = 1;
        }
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

    snprintf(out_expr1, cap1, "%.127s", parts[0]);
    *out_xmin = xmin;
    *out_xmax = xmax;
    return 1;
}

int ui_can_plot(const char *spec) {
    char expr1[128], expr2[72];
    int has2 = 0;
    double xmin = -10.0, xmax = 10.0;
    if (!plot_parse_spec2(spec, expr1, sizeof(expr1), expr2, sizeof(expr2), &has2, &xmin, &xmax)) {
        return 0;
    }
    double ys1[32], ys2[32];
    uint8_t val1[32], val2[32];
    double ymin = -1.0, ymax = 1.0;
    return plot_sample_and_scale2(expr1, has2 ? expr2 : NULL, 0, xmin, xmax, 32,
                                  ys1, val1, has2 ? ys2 : NULL, has2 ? val2 : NULL,
                                  &ymin, &ymax);
}

int ui_msg_set_plot(UIState *ui, int idx, const char *spec) {
    if (!ui || idx < 0 || idx >= ui->msg_count || !spec) {
        return 0;
    }
    UIMsg *m = &ui->msgs[idx];
    memset(&m->plot, 0, sizeof(m->plot));

    char expr1[128], expr2[72];
    int has2 = 0;
    double xmin = -10.0, xmax = 10.0;
    if (!plot_parse_spec2(spec, expr1, sizeof(expr1), expr2, sizeof(expr2), &has2, &xmin, &xmax)) {
        return 0;
    }

    double ys1[UI_PLOT_W], ys2[UI_PLOT_W];
    uint8_t val1[UI_PLOT_W], val2[UI_PLOT_W];
    double ymin = -1.0, ymax = 1.0;
    if (!plot_sample_and_scale2(expr1, has2 ? expr2 : NULL, 0, xmin, xmax, UI_PLOT_W,
                                ys1, val1, has2 ? ys2 : NULL, has2 ? val2 : NULL,
                                &ymin, &ymax)) {
        return 0;
    }

    snprintf(m->plot.expr, sizeof(m->plot.expr), "%.71s", expr1);
    m->plot.has_expr2 = has2;
    if (has2) {
        snprintf(m->plot.expr2, sizeof(m->plot.expr2), "%.71s", expr2);
    }
    m->plot.xmin = xmin;
    m->plot.xmax = xmax;
    m->plot.ymin = ymin;
    m->plot.ymax = ymax;

    double span = ymax - ymin;
    for (int i = 0; i < UI_PLOT_W; i++) {
        if (!val1[i]) {
            m->plot.py[i] = -1;
        } else {
            double norm = (ys1[i] - ymin) / span;
            if (norm < -0.05 || norm > 1.05) {
                m->plot.py[i] = -1;
            } else {
                int py = (int)round((double)(UI_PLOT_H - 1) * (1.0 - norm));
                if (py < 0) py = 0;
                if (py >= UI_PLOT_H) py = UI_PLOT_H - 1;
                m->plot.py[i] = (int8_t)py;
            }
        }
        if (has2) {
            if (!val2[i]) {
                m->plot.py2[i] = -1;
            } else {
                double norm2 = (ys2[i] - ymin) / span;
                if (norm2 < -0.05 || norm2 > 1.05) {
                    m->plot.py2[i] = -1;
                } else {
                    int py2 = (int)round((double)(UI_PLOT_H - 1) * (1.0 - norm2));
                    if (py2 < 0) py2 = 0;
                    if (py2 >= UI_PLOT_H) py2 = UI_PLOT_H - 1;
                    m->plot.py2[i] = (int8_t)py2;
                }
            }
        } else {
            m->plot.py2[i] = -1;
        }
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

    /* Optional 2nd curve segments (quiet dashed neutral COL_PLOT_CURVE2) */
    if (pl->has_expr2) {
        int px2 = -1, py2_prev = -1;
        for (int i = 0; i < pw; i++) {
            int sidx = (pw == UI_PLOT_W) ? i : ((i * (UI_PLOT_W - 1)) / ((pw > 1) ? (pw - 1) : 1));
            int sy = pl->py2[sidx];
            if (sy < 0) {
                px2 = -1;
                py2_prev = -1;
                continue;
            }
            int cur_x = px + i;
            int cur_y = py + sy;
            if (cur_y <= py) cur_y = py + 1;
            if (cur_y >= py + ph - 1) cur_y = py + ph - 2;
            if ((i % 5) < 3) {
                if (px2 >= 0) {
                    int dy = cur_y - py2_prev;
                    if (dy < 0) dy = -dy;
                    if (dy <= ph / 2) {
                        draw_line_clipped(fb, px2, py2_prev, cur_x, cur_y, COL_PLOT_CURVE2,
                                          px + 1, px + pw - 1, clip_y0, clip_y1);
                    }
                } else if (cur_x >= px + 1 && cur_x < px + pw - 1 &&
                           cur_y >= clip_y0 && cur_y < clip_y1) {
                    fb[cur_y * LCD_W + cur_x] = COL_PLOT_CURVE2;
                }
            }
            px2 = ((i % 5) < 3) ? cur_x : -1;
            py2_prev = cur_y;
        }
    }

    char x0s[16], x1s[16], pexpr[80], pexpr2[80], cap[80];
    nspire_format_num(pl->xmin, x0s, sizeof(x0s));
    nspire_format_num(pl->xmax, x1s, sizeof(x1s));
    ui_pretty_print_math(pl->expr, pexpr, sizeof(pexpr));
    if (pl->has_expr2) {
        ui_pretty_print_math(pl->expr2, pexpr2, sizeof(pexpr2));
        snprintf(cap, sizeof(cap), "%.10s;%.10s [%.8s,%.8s]", pexpr, pexpr2, x0s, x1s);
    } else {
        snprintf(cap, sizeof(cap), "y=%.20s [%.12s,%.12s]", pexpr, x0s, x1s);
    }
    draw_text(fb, px + 2, py + ph + 3, cap, COL_TEXT_MUTED, cy0, cy1);
    return total_h;
}

/* =========================================================================
 * Borderless Notebook Cell Measure & Render Engine (In[n] / Out[n])
 * ========================================================================= */

#define NB_RAIL_X     8
#define NB_TAG_X      14
#define NB_CONTENT_X  50
#define NB_CONTENT_W  262 /* 320 - 50 - 8 */

static void format_pill_label(const UIMsg *m, int is_pending, int slot,
                              int show_drawer, int max_chars, char *out, size_t cap) {
    if (is_pending) {
        snprintf(out, cap, "...");
        return;
    }
    char pres[112];
    ui_pretty_print_math(m->calcs[slot].result, pres, sizeof(pres));
    char arrow = show_drawer ? 'v' : '>';
    int rlen = text_display_len(pres);
    if (max_chars > 6 && rlen + 2 > max_chars) {
        int keep = max_chars - 5;
        if (keep < 1) keep = 1;
        if (keep > 64) keep = 64;
        snprintf(out, cap, "%.*s.. %c", keep, pres, arrow);
        return;
    }
    snprintf(out, cap, "%.96s %c", pres, arrow);
}

static int calc_drawer_box(uint16_t *fb, const UIMsg *m, int dx, int dy, int dw, int draw) {
    int max_chars = (dw - 10) / FONT_CELL_W;
    if (max_chars < 10) max_chars = 10;

    int total_rows = 0;
    for (int k = 0; k < m->n_calcs; k++) {
        char pexpr[128], pres[128], line_buf[224];
        ui_pretty_print_math(m->calcs[k].expr, pexpr, sizeof(pexpr));
        ui_pretty_print_math(m->calcs[k].result, pres, sizeof(pres));
        snprintf(line_buf, sizeof(line_buf), "%s  %.92s = %.92s",
                 m->calcs[k].is_cas ? "CAS" : "C", pexpr, pres);
        int len = (int)strlen(line_buf);
        int rows_k = (len + max_chars - 1) / max_chars;
        total_rows += (rows_k < 1) ? 1 : rows_k;
    }

    int dh = 6 + total_rows * 9;
    if (!draw) {
        return dh;
    }

    draw_round_rect(fb, dx, dy, dw, dh, 2,
                    COL_CARD, COL_HAIRLINE, CHAT_TOP, CHAT_BOTTOM);
    int cur_row = 0;
    for (int k = 0; k < m->n_calcs; k++) {
        char pexpr[128], pres[128], line_buf[224];
        ui_pretty_print_math(m->calcs[k].expr, pexpr, sizeof(pexpr));
        ui_pretty_print_math(m->calcs[k].result, pres, sizeof(pres));
        snprintf(line_buf, sizeof(line_buf), "%s  %.92s = %.92s",
                 m->calcs[k].is_cas ? "CAS" : "C", pexpr, pres);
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
            draw_text(fb, dx + 5, dy + 4 + (cur_row + r) * 9,
                      chunk, m->calcs[k].is_cas ? COL_TEXT_SEC : COL_TEXT_MUTED,
                      CHAT_TOP, CHAT_BOTTOM);
        }
        cur_row += rows_k;
    }
    return dh;
}

/*
 * Borderless Jupyter/Scratchpad notebook cell layout:
 *   x=8..9   : 2px vertical rail (COL_HAIRLINE for user, COL_ACCENT for AI)
 *   x=14..48 : monospace margin tag ("In[n]" / "Out[n]" / "nAI")
 *   x=50..311: proportional sans prose (500-weight bold for user), mono pills & drawers
 */
static int ui_is_replyable_msg(const UIState *ui, int idx) {
    return (ui && idx > 0 && idx < ui->msg_count && ui->msgs[idx].is_ai) ? 1 : 0;
}

static int ui_cell_num_for_msg(const UIState *ui, int idx) {
    if (!ui || idx < 0 || idx >= ui->msg_count) return 0;
    int cell_num = 0;
    for (int i = 0; i <= idx; i++) {
        if (!ui->msgs[i].is_ai) {
            cell_num++;
        }
    }
    return cell_num;
}

static int ui_toggle_pin_msg(UIState *ui, int idx) {
    if (!ui_is_replyable_msg(ui, idx)) {
        return 0;
    }
    if (ui->reply_msg_idx == idx) {
        ui->reply_msg_idx = -1;
        ui->reply_cell_num = 0;
    } else {
        ui->reply_msg_idx = idx;
        ui->reply_cell_num = ui_cell_num_for_msg(ui, idx);
    }
    return 1;
}

static int measure_or_draw_msg(uint16_t *fb, const UIMsg *m, int by,
                               const char *margin_tag, int show_drawer,
                               int is_focused, int is_pinned, int draw) {
    int inner_w = NB_CONTENT_W;
    int bold = m->is_ai ? 0 : 1;
    uint16_t text_col = m->is_ai ? COL_TEXT_SEC : COL_TEXT;
    int space_w = char_prop_adv(' ', bold);
    int pen_x = 0;
    int pen_y = 2;
    int line_has_pill = 0;

    if (draw && (is_focused || is_pinned)) {
        int bg_h = measure_or_draw_msg(fb, m, by, margin_tag, show_drawer, 0, 0, 0);
        uint16_t hbg = is_pinned ? COL_ACCENT_BG : COL_CARD;
        fill_rect(fb, NB_RAIL_X, by, 311 - NB_RAIL_X + 1, bg_h - 1, hbg, CHAT_TOP, CHAT_BOTTOM);
    }

    char pretty_buf[UI_MSG_MAX_TEXT];
    ui_pretty_print_math(m->text, pretty_buf, sizeof(pretty_buf));
    const char *p = pretty_buf;
    while (*p != '\0') {
        unsigned char uc = (unsigned char)*p;
        if (uc == '\n') {
            pen_y += line_has_pill ? (FONT_LINE_H + 4) : FONT_LINE_H;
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
            int pill_w = (int)strlen(plabel) * FONT_CELL_W + 8;
            if (pill_w > inner_w) pill_w = inner_w;

            if (pen_x > 0 && pen_x + pill_w > inner_w) {
                pen_y += line_has_pill ? (FONT_LINE_H + 4) : FONT_LINE_H;
                pen_x = 0;
                line_has_pill = 0;
            }
            if (draw) {
                int px = NB_CONTENT_X + pen_x;
                int py = by + pen_y - 2;
                int is_cas = (!is_pending && m->calcs[slot].is_cas);
                uint16_t pbg  = is_cas ? COL_ACCENT_BG : COL_RAISED;
                uint16_t pbrd = is_cas ? COL_ACCENT : COL_HAIRLINE;
                uint16_t ptxt = is_cas ? COL_ACCENT : COL_TEXT;
                draw_round_rect(fb, px, py, pill_w, 12, 2, pbg, pbrd, CHAT_TOP, CHAT_BOTTOM);
                draw_text(fb, px + 4, py + 3, plabel, ptxt, CHAT_TOP, CHAT_BOTTOM);
            }
            pen_x += pill_w + 3;
            line_has_pill = 1;
            p++;
            continue;
        }

        if (*p == ' ') {
            if (pen_x > 0 && pen_x + space_w <= inner_w) {
                pen_x += space_w;
            }
            p++;
            continue;
        }

        int wchars = 0;
        int word_w = 0;
        while (p[wchars] != '\0') {
            unsigned char wc = (unsigned char)p[wchars];
            if (wc == ' ' || wc == '\n' || wc < 0x20u) break;
            word_w += char_prop_adv(wc, bold);
            wchars++;
        }

        if (pen_x > 0 && pen_x + word_w > inner_w) {
            pen_y += line_has_pill ? (FONT_LINE_H + 4) : FONT_LINE_H;
            pen_x = 0;
            line_has_pill = 0;
        }

        for (int i = 0; i < wchars; i++) {
            unsigned char wc = (unsigned char)p[i];
            int cw = char_prop_adv(wc, bold);
            if (pen_x + cw > inner_w && pen_x > 0) {
                pen_y += line_has_pill ? (FONT_LINE_H + 4) : FONT_LINE_H;
                pen_x = 0;
                line_has_pill = 0;
            }
            if (draw) {
                draw_char_prop(fb, NB_CONTENT_X + pen_x, by + pen_y,
                               wc, text_col, bold, CHAT_TOP, CHAT_BOTTOM);
            }
            pen_x += cw;
        }
        p += wchars;
    }

    int last_row_h = line_has_pill ? (FONT_LINE_H + 3) : FONT_LINE_H;
    int text_end_y = pen_y + ((m->text_len > 0) ? last_row_h : FONT_LINE_H);

    if (m->is_ai && m->plot.active) {
        int plot_h = draw_plot_box(fb, &m->plot, NB_CONTENT_X, by + text_end_y + 2,
                                   inner_w, draw);
        text_end_y += 2 + plot_h + 2;
    }

    if (show_drawer && m->is_ai && m->n_calcs > 0) {
        int drawer_h = calc_drawer_box(fb, m, NB_CONTENT_X, by + text_end_y + 2,
                                       inner_w, draw);
        text_end_y += 2 + drawer_h + 2;
    }

    if (draw) {
        uint16_t rail_col = (m->is_ai || is_pinned) ? COL_ACCENT : COL_HAIRLINE;
        fill_rect(fb, NB_RAIL_X, by + 1, 2, text_end_y - 2, rail_col, CHAT_TOP, CHAT_BOTTOM);
        if (margin_tag && margin_tag[0] != '\0') {
            uint16_t tag_col = (is_pinned || is_focused) ? COL_ACCENT : COL_TEXT_MUTED;
            draw_text(fb, NB_TAG_X, by + 2, margin_tag, tag_col, CHAT_TOP, CHAT_BOTTOM);
        }
        if (is_pinned) {
            const char *lbl = "PINNED";
            int lw = (int)strlen(lbl) * FONT_CELL_W;
            draw_text(fb, 310 - lw, by + 2, lbl, COL_ACCENT, CHAT_TOP, CHAT_BOTTOM);
        } else if (is_focused) {
            const char *lbl = "CLICK:REPLY";
            int lw = (int)strlen(lbl) * FONT_CELL_W;
            draw_text(fb, 310 - lw, by + 2, lbl, COL_TEXT_MUTED, CHAT_TOP, CHAT_BOTTOM);
        }
    }

    return text_end_y + 2;
}

static void ui_ensure_msg_visible(UIState *ui, int target_idx) {
    if (!ui || target_idx < 0 || target_idx >= ui->msg_count) return;
    int y = 8;
    int target_y = 8;
    int target_h = 16;
    for (int i = 0; i < ui->msg_count; i++) {
        int h = measure_or_draw_msg(ui->fb, &ui->msgs[i], 0, "",
                                    ui->show_calc_drawer, 0, 0, 0);
        if (i == target_idx) {
            target_y = y;
            target_h = h;
        }
        int paired = (i + 1 < ui->msg_count && !ui->msgs[i].is_ai && ui->msgs[i + 1].is_ai);
        y += h + (paired ? 4 : 10);
    }
    int view_h = CHAT_BOTTOM - CHAT_TOP;
    ui->max_scroll = (y > view_h) ? (y - view_h) : 0;
    if (target_y < ui->scroll_y) {
        ui->scroll_y = target_y - 4;
    } else if (target_y + target_h > ui->scroll_y + view_h) {
        ui->scroll_y = target_y + target_h - view_h + 6;
    }
    if (ui->scroll_y < 0) ui->scroll_y = 0;
    if (ui->scroll_y > ui->max_scroll) ui->scroll_y = ui->max_scroll;
    ui->auto_scroll = 0;
}

static int ui_step_focus_ai(UIState *ui, int dir) {
    if (!ui || ui->msg_count <= 1) return 0;
    if (dir < 0) {
        int start = (ui->focus_msg_idx < 0) ? (ui->msg_count - 1) : (ui->focus_msg_idx - 1);
        for (int i = start; i >= 1; i--) {
            if (ui_is_replyable_msg(ui, i)) {
                ui->focus_msg_idx = i;
                ui_ensure_msg_visible(ui, i);
                return 1;
            }
        }
        return 0;
    } else {
        if (ui->focus_msg_idx < 0) return 0;
        for (int i = ui->focus_msg_idx + 1; i < ui->msg_count; i++) {
            if (ui_is_replyable_msg(ui, i)) {
                ui->focus_msg_idx = i;
                ui_ensure_msg_visible(ui, i);
                return 1;
            }
        }
        ui->focus_msg_idx = -1;
        ui->auto_scroll = 1;
        return 1;
    }
}

static int ui_find_visible_replyable(const UIState *ui) {
    if (!ui || ui->msg_count <= 1) return -1;
    int view_mid = ui->scroll_y + (CHAT_BOTTOM - CHAT_TOP) / 2;
    int best = -1;
    int best_dist = 1000000;
    int y = 8;
    for (int i = 0; i < ui->msg_count; i++) {
        int h = measure_or_draw_msg((uint16_t *)ui->fb, &ui->msgs[i], 0, "",
                                    ui->show_calc_drawer, 0, 0, 0);
        if (ui_is_replyable_msg(ui, i)) {
            int cy = y + h / 2;
            int d = (cy >= view_mid) ? (cy - view_mid) : (view_mid - cy);
            if (y + h >= ui->scroll_y && y <= ui->scroll_y + (CHAT_BOTTOM - CHAT_TOP) &&
                d < best_dist) {
                best_dist = d;
                best = i;
            }
        }
        int paired = (i + 1 < ui->msg_count && !ui->msgs[i].is_ai && ui->msgs[i + 1].is_ai);
        y += h + (paired ? 4 : 10);
    }
    if (best >= 0) return best;
    for (int i = ui->msg_count - 1; i >= 1; i--) {
        if (ui_is_replyable_msg(ui, i)) return i;
    }
    return -1;
}

/* =========================================================================
 * Persistent 24px Top Tab Bar, Input Bar & Menus (unslop Graphite + Teal)
 * ========================================================================= */

typedef struct {
    UITab       id;
    const char *label;
    int         x;
    int         w;
} TabDef;

static const TabDef TAB_DEFS[4] = {
    { UI_TAB_CHAT,  "Chat",  4,   46 },
    { UI_TAB_PLOT,  "Plot",  50,  46 },
    { UI_TAB_NOTES, "Notes", 96,  52 },
    { UI_TAB_TOOLS, "Tools", 148, 52 }
};

typedef struct {
    const char *label;
    const char *insert_text;   /* NULL for non-insert actions */
    int         cursor_offset; /* >=0: offset from insert pos; -1: end of inserted text */
    UIAction    action;        /* UI_ACT_* when insert_text == NULL */
    int         toggle_var;    /* 1 to toggle show_calc_drawer */
} MenuItem;

#define UI_MENU_ITEMS 15

static const MenuItem MENU_EN[UI_MENU_ITEMS] = {
    {"Ohm: R = ? if V = , I = ",    "R = ? if V = , I = ", 13, UI_ACT_NONE,         0},
    {"Freq: f = ? if T =  ms",      "f = ? if T =  ms",    13, UI_ACT_NONE,         0},
    {"Power: P = ? if V = , I = ",  "P = ? if V = , I = ", 13, UI_ACT_NONE,         0},
    {"Unit: + mA",                  " mA",                 -1, UI_ACT_NONE,         0},
    {"Unit: + kohm",                " kohm",               -1, UI_ACT_NONE,         0},
    {"Unit: + km/h",                " km/h",               -1, UI_ACT_NONE,         0},
    {"Run /demo prompt",            NULL,                  -1, UI_ACT_DEMO,         0},
    {"Run /bench profiler",         NULL,                  -1, UI_ACT_BENCH,        0},
    {"Toggle calc drawer [VAR]",    NULL,                  -1, UI_ACT_NONE,         1},
    {"Switch EN / FR [TAB]",        NULL,                  -1, UI_ACT_SWITCH_LANG,  0},
    {"Export Chat (.tns) [Ctrl+S]", NULL,                  -1, UI_ACT_EXPORT,       0},
    {"View Saved Notes [/notes]",   NULL,                  -1, UI_ACT_VIEW_NOTES,   0},
    {"Load Session [/load]",        NULL,                  -1, UI_ACT_LOAD_SESSION, 0},
    {"Clear chat history [DOC]",    NULL,                  -1, UI_ACT_CLEAR,        0},
    {"Exit nAI",                    NULL,                  -1, UI_ACT_QUIT,         0}
};

static const MenuItem MENU_FR[UI_MENU_ITEMS] = {
    {"Ohm: R = ? si U = , I = ",    "R = ? si U = , I = ", 13, UI_ACT_NONE,         0},
    {"Freq: f = ? si T =  ms",      "f = ? si T =  ms",    13, UI_ACT_NONE,         0},
    {"Puiss: P = ? si U = , I = ",  "P = ? si U = , I = ", 13, UI_ACT_NONE,         0},
    {"Unit\x90: + mA",              " mA",                 -1, UI_ACT_NONE,         0},
    {"Unit\x90: + k\x82",           " kohm",               -1, UI_ACT_NONE,         0},
    {"Unit\x90: + km/h",            " km/h",               -1, UI_ACT_NONE,         0},
    {"Lancer /demo",                NULL,                  -1, UI_ACT_DEMO,         0},
    {"Lancer /bench",               NULL,                  -1, UI_ACT_BENCH,        0},
    {"D\x90" "tails calcul [VAR]",  NULL,                  -1, UI_ACT_NONE,         1},
    {"Changer FR / EN [TAB]",       NULL,                  -1, UI_ACT_SWITCH_LANG,  0},
    {"Exporter (.tns) [Ctrl+S]",    NULL,                  -1, UI_ACT_EXPORT,       0},
    {"Lire notes [/notes]",         NULL,                  -1, UI_ACT_VIEW_NOTES,   0},
    {"Charger session [/load]",     NULL,                  -1, UI_ACT_LOAD_SESSION, 0},
    {"Effacer discussion [DOC]",    NULL,                  -1, UI_ACT_CLEAR,        0},
    {"Quitter nAI",                 NULL,                  -1, UI_ACT_QUIT,         0}
};

static const char *menu_label(int is_fr, int idx) {
    if (idx < 0 || idx >= UI_MENU_ITEMS) {
        return "";
    }
    return is_fr ? MENU_FR[idx].label : MENU_EN[idx].label;
}

static void render_header(UIState *ui) {
    fill_rect(ui->fb, 0, 0, LCD_W, HEADER_H - 1, COL_CHROME, 0, HEADER_H);
    fill_rect(ui->fb, 0, HEADER_H - 1, LCD_W, 1, COL_HAIRLINE, 0, HEADER_H);

    for (int i = 0; i < 4; i++) {
        const TabDef *td = &TAB_DEFS[i];
        int active = (ui->active_tab == (int)td->id);
        if (active) {
            fill_rect(ui->fb, td->x, 4, td->w, HEADER_H - 4, COL_BG, 0, HEADER_H);
            fill_rect(ui->fb, td->x, HEADER_H - 2, td->w, 2, COL_ACCENT, 0, HEADER_H);
        }
        draw_tab_icon(ui->fb, td->id, td->x + 5, 8,
                      active ? COL_TEXT : COL_TEXT_MUTED, 0, HEADER_H);
        draw_text_prop(ui->fb, td->x + 17, 9, td->label,
                       active ? COL_TEXT : COL_TEXT_MUTED, active ? 1 : 0, 0, HEADER_H);
    }

    /* Quiet right-aligned mono meta (no loud bordered pills). */
    char meta[48];
    if (ui->generating && ui->status_text[0] != '\0') {
        snprintf(meta, sizeof(meta), "%.18s", ui->status_text);
    } else if (ui->status_text[0] != '\0') {
        snprintf(meta, sizeof(meta), "%.7s %.11s", ui->lang_badge, ui->status_text);
    } else {
        snprintf(meta, sizeof(meta), "%.16s", ui->lang_badge);
    }
    int mw = text_display_len(meta) * FONT_CELL_W;
    int mx = LCD_W - 6 - mw;
    if (mx < 204) mx = 204;
    if (ui->show_calc_drawer && mx >= 210) {
        fill_rect(ui->fb, mx - 6, 11, 3, 3, COL_ACCENT, 0, HEADER_H);
    }
    draw_text(ui->fb, mx, 9, meta,
              ui->generating ? COL_ACCENT : COL_TEXT_MUTED, 0, HEADER_H);
}

static void render_input_bar(UIState *ui) {
    fill_rect(ui->fb, 0, CHAT_BOTTOM, LCD_W, 1, COL_HAIRLINE, CHAT_BOTTOM, LCD_H);
    fill_rect(ui->fb, 0, CHAT_BOTTOM + 1, LCD_W, INPUT_H - 1,
              COL_CHROME, CHAT_BOTTOM, LCD_H);

    int ty = CHAT_BOTTOM + 9;
    draw_text(ui->fb, 8, ty, ">", COL_TEXT_MUTED, CHAT_BOTTOM, LCD_H);

    int text_x = 18;
    int right_zone = (ui->shift_held || ui->ctrl_held) ? 20 : 56;
    int max_x = LCD_W - right_zone;

    if (ui->reply_msg_idx >= 0 && ui->reply_cell_num > 0) {
        char rchip[16];
        snprintf(rchip, sizeof(rchip), "@Out%d", ui->reply_cell_num);
        int cw = (int)strlen(rchip) * FONT_CELL_W + 6;
        draw_round_rect(ui->fb, text_x, CHAT_BOTTOM + 6, cw, 12, 2,
                        COL_ACCENT_BG, COL_ACCENT, CHAT_BOTTOM, LCD_H);
        draw_text(ui->fb, text_x + 3, CHAT_BOTTOM + 9, rchip, COL_ACCENT, CHAT_BOTTOM, LCD_H);
        text_x += cw + 4;
    }

    if (ui->input_len == 0 && !ui->generating) {
        fill_rect(ui->fb, text_x, CHAT_BOTTOM + 6, 2, 12, COL_ACCENT, CHAT_BOTTOM, LCD_H);
        const char *ph = (ui->reply_msg_idx >= 0)
                         ? (ui->is_fr ? "Suite (Esc=annuler)" : "Follow-up (Esc=cancel)")
                         : (ui->is_fr ? "Question ou = expr" : "Ask a question or = expr");
        draw_text_prop(ui->fb, text_x + 5, ty, ph, COL_TEXT_MUTED, 0, CHAT_BOTTOM, LCD_H);
    } else {
        int max_w = max_x - text_x;
        int cursor = ui->input_cursor;
        if (cursor < 0) cursor = 0;
        if (cursor > ui->input_len) cursor = ui->input_len;

        int start = 0;
        while (start < cursor) {
            char tmp[UI_INPUT_CAP];
            int len = cursor - start;
            memcpy(tmp, ui->input + start, (size_t)len);
            tmp[len] = '\0';
            if (text_prop_width(tmp, 0) <= max_w - 6) break;
            start++;
        }
        int vis_len = ui->input_len - start;
        char vis[UI_INPUT_CAP];
        if (vis_len < 0) vis_len = 0;
        memcpy(vis, ui->input + start, (size_t)vis_len);
        vis[vis_len] = '\0';
        draw_text_prop(ui->fb, text_x, ty, vis, COL_TEXT, 0, CHAT_BOTTOM, LCD_H);

        if (!ui->generating) {
            char pre[UI_INPUT_CAP];
            int plen = cursor - start;
            if (plen < 0) plen = 0;
            memcpy(pre, ui->input + start, (size_t)plen);
            pre[plen] = '\0';
            int cur_x = text_x + text_prop_width(pre, 0);
            if (cur_x <= max_x) {
                fill_rect(ui->fb, cur_x, CHAT_BOTTOM + 6, 2, 12, COL_ACCENT, CHAT_BOTTOM, LCD_H);
            }
        }
    }

    if (ui->shift_held || ui->ctrl_held) {
        draw_keycap(ui->fb, LCD_W - 18, CHAT_BOTTOM + 6,
                    ui->ctrl_held ? "C" : "S", CHAT_BOTTOM, LCD_H);
    } else {
        int kx = draw_keycap(ui->fb, LCD_W - 56, CHAT_BOTTOM + 6, "VAR", CHAT_BOTTOM, LCD_H);
        draw_keycap(ui->fb, LCD_W - 56 + kx + 4, CHAT_BOTTOM + 6, "DOC", CHAT_BOTTOM, LCD_H);
    }
}

static void render_menu_overlay(UIState *ui) {
    int mx = 22;
    int my = 8;
    int mw = 276;
    int mh = 224;
    draw_round_rect(ui->fb, mx, my, mw, mh, BUBBLE_RADIUS,
                    COL_CARD, COL_HAIRLINE, 0, LCD_H);
    draw_text_prop(ui->fb, mx + 10, my + 5,
                   ui->is_fr ? "Modeles STEM (Up/Dn/Enter)" : "STEM templates (Up/Dn/Enter)",
                   COL_TEXT, 1, 0, LCD_H);
    fill_rect(ui->fb, mx + 6, my + 15, mw - 12, 1, COL_HAIRLINE, 0, LCD_H);

    for (int i = 0; i < UI_MENU_ITEMS; i++) {
        int ry = my + 19 + i * 13;
        if (i == ui->menu_sel) {
            draw_round_rect(ui->fb, mx + 6, ry - 1, mw - 12, 11, 2,
                            COL_RAISED, COL_ACCENT, 0, LCD_H);
        }
        draw_text_prop(ui->fb, mx + 12, ry + 1, menu_label(ui->is_fr, i),
                       (i == ui->menu_sel) ? COL_TEXT : COL_TEXT_SEC,
                       (i == ui->menu_sel) ? 1 : 0, 0, LCD_H);
    }
}

/* =========================================================================
 * Scratchpad-Style Math Popup Grids (pi, trig, Ctrl+= Ineq, Book/Templates)
 * ========================================================================= */

typedef struct {
    const char *label;
    const char *insert_text;
    int         cursor_offset;
} PopupItem;

static const PopupItem POPUP_TRIG_ITEMS[6] = {
    {"sin(",  "sin(",  -1}, {"cos(",  "cos(",  -1}, {"tan(",  "tan(",  -1},
    {"asin(", "asin(", -1}, {"acos(", "acos(", -1}, {"atan(", "atan(", -1}
};

static const PopupItem POPUP_CONST_ITEMS[9] = {
    {"\x81",  "\x81",  -1}, {"e",    "e",    -1}, {"i",    "i",    -1},
    {"\x8B",  "\x8B",  -1}, {"\x84", "\x84", -1}, {"\x83", "\x83", -1},
    {"\x82",  " \x82", -1}, {"\x80(", "\x80(", -1}, {"\x87", "\x87", -1}
};

static const PopupItem POPUP_INEQ_ITEMS[6] = {
    {"\x8A", "\x8A", -1}, {"\x88", "\x88", -1}, {"\x89", "\x89", -1},
    {"<",    "<",    -1}, {">",    ">",    -1}, {"=",    "=",    -1}
};

static const PopupItem POPUP_CAS_ITEMS[9] = {
    {"()/()",      "()/()",       1}, {"\x80(",   "\x80(",    -1}, {"\x8C",    "\x8C",    -1},
    {"\x8D",       "\x8D",       -1}, {"ln(",     "ln(",      -1}, {"log(",    "log(",    -1},
    {"solve(",     "solve(",     -1}, {"diff(",   "diff(",    -1}, {"integrate(", "integrate(", -1}
};

static void popup_grid_meta(int mode, int *out_cols, int *out_rows, int *out_count,
                            const PopupItem **out_items, const char **out_title) {
    if (mode == UI_POPUP_TRIG) {
        *out_cols = 3; *out_rows = 2; *out_count = 6;
        *out_items = POPUP_TRIG_ITEMS;
        *out_title = "Trig [Arrows/Touch/Enter]";
    } else if (mode == UI_POPUP_CONST) {
        *out_cols = 3; *out_rows = 3; *out_count = 9;
        *out_items = POPUP_CONST_ITEMS;
        *out_title = "Constants & Symbols";
    } else if (mode == UI_POPUP_INEQ) {
        *out_cols = 3; *out_rows = 2; *out_count = 6;
        *out_items = POPUP_INEQ_ITEMS;
        *out_title = "Relations & Inequalities";
    } else if (mode == UI_POPUP_CAS) {
        *out_cols = 3; *out_rows = 3; *out_count = 9;
        *out_items = POPUP_CAS_ITEMS;
        *out_title = "Math Templates & CAS";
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
    const PopupItem *items = NULL;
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
    const PopupItem *items = NULL;
    const char *title = NULL;
    popup_grid_meta(ui->popup_mode, &cols, &rows, &count, &items, &title);
    if (items && ui->popup_sel >= 0 && ui->popup_sel < count) {
        ui_insert_text(ui, items[ui->popup_sel].insert_text,
                       items[ui->popup_sel].cursor_offset);
    }
    ui->popup_mode = UI_POPUP_NONE;
    ui->popup_sel = 0;
}

static void render_popup_grid(UIState *ui) {
    int cols = 1, rows = 1, count = 0;
    const PopupItem *items = NULL;
    const char *title = NULL;
    popup_grid_meta(ui->popup_mode, &cols, &rows, &count, &items, &title);
    if (!items || count <= 0) return;

    int is_cas = (ui->popup_mode == UI_POPUP_CAS);
    int cell_w = 72;
    int cell_h = (rows >= 3) ? 18 : 19;
    int gap_x = 6;
    int gap_y = (rows >= 3) ? 4 : 5;
    int pad_x = 6;
    int pw = 2 * pad_x + cols * cell_w + (cols - 1) * gap_x;
    int ph = 24 + rows * cell_h + (rows - 1) * gap_y + 6;
    int px = (LCD_W - pw) / 2;
    int py = CHAT_BOTTOM - ph - 4;

    draw_round_rect(ui->fb, px, py, pw, ph, BUBBLE_RADIUS,
                    COL_CARD, COL_HAIRLINE, 0, LCD_H);
    draw_text_prop(ui->fb, px + 8, py + 5, title,
                   is_cas ? COL_ACCENT : COL_TEXT, 1, 0, LCD_H);
    fill_rect(ui->fb, px + 6, py + 16, pw - 12, 1, COL_HAIRLINE, 0, LCD_H);

    for (int i = 0; i < count; i++) {
        int r = i / cols;
        int c = i % cols;
        int cx = px + pad_x + c * (cell_w + gap_x);
        int cy = py + 22 + r * (cell_h + gap_y);
        int sel = (i == ui->popup_sel);

        uint16_t bg  = sel ? (is_cas ? COL_ACCENT_BG : COL_RAISED) : COL_CHROME;
        uint16_t brd = sel ? COL_ACCENT : COL_HAIRLINE;
        uint16_t txt = sel ? COL_TEXT : COL_TEXT_SEC;

        draw_round_rect(ui->fb, cx, cy, cell_w, cell_h, 2, bg, brd, 0, LCD_H);
        int tlen = text_display_len(items[i].label);
        int tx = cx + (cell_w - tlen * FONT_CELL_W) / 2;
        if (tx < cx + 2) tx = cx + 2;
        draw_text(ui->fb, tx, cy + (cell_h - 7) / 2, items[i].label, txt, 0, LCD_H);
    }
}

/* =========================================================================
 * Interactive Full-Screen <plot> Viewer (320x240 Trace, Zoom & Root HUD)
 * ========================================================================= */

void ui_show_toast(UIState *ui, const char *msg) {
    if (!ui || !msg) return;
    snprintf(ui->toast_text, sizeof(ui->toast_text), "%s", msg);
    ui->toast_frames = 140;
}

void ui_plot_viewer_trace(UIState *ui, int cursor_px) {
    if (!ui || !ui->plot_view.active) return;
    UIPlotViewer *pv = &ui->plot_view;
    if (cursor_px < 0) cursor_px = 0;
    if (cursor_px >= LCD_W) cursor_px = LCD_W - 1;
    pv->cursor_px = cursor_px;

    double dx_pix = (pv->xmax - pv->xmin) / (double)(LCD_W - 1);
    double xv = pv->xmin + dx_pix * (double)cursor_px;
    int err = 0;
    double yv = nspire_eval_expr(pv->expr, xv, 1, &err);
    pv->trace_x = xv;
    pv->trace_y = yv;
    pv->trace_valid = (err == 0 && isfinite(yv)) ? 1 : 0;
    pv->near_root = 0;
    pv->root_x = 0.0;

    if (pv->trace_valid) {
        double yspan = fabs(pv->ymax - pv->ymin);
        if (yspan < 1e-9) yspan = 1.0;
        double xL = xv - 1.5 * dx_pix;
        double xR = xv + 1.5 * dx_pix;
        int eL = 0, eR = 0;
        double yL = nspire_eval_expr(pv->expr, xL, 1, &eL);
        double yR = nspire_eval_expr(pv->expr, xR, 1, &eR);
        if (!eL && !eR && isfinite(yL) && isfinite(yR) && yL * yR <= 0.0) {
            double a = xL, b = xR, fa = yL;
            for (int it = 0; it < 16; it++) {
                double mid = 0.5 * (a + b);
                int em = 0;
                double fm = nspire_eval_expr(pv->expr, mid, 1, &em);
                if (em || !isfinite(fm)) break;
                if (fa * fm <= 0.0) { b = mid; } else { a = mid; fa = fm; }
            }
            pv->near_root = 1;
            pv->root_x = 0.5 * (a + b);
        } else if (fabs(yv) < 0.025 * yspan) {
            pv->near_root = 1;
            pv->root_x = xv;
        }
    }

    pv->trace_y2_valid = 0;
    if (pv->has_expr2 && pv->expr2[0] != '\0') {
        int e2 = 0;
        double y2 = nspire_eval_expr(pv->expr2, xv, 1, &e2);
        if (e2 == 0 && isfinite(y2)) {
            pv->trace_y2 = y2;
            pv->trace_y2_valid = 1;
        }
    }

    pv->trace_dy_valid = 0;
    if (pv->deriv_overlay) {
        int ed = 0;
        double dy = eval_deriv_point(pv, xv, dx_pix, &ed);
        if (ed == 0 && isfinite(dy)) {
            pv->trace_dy = dy;
            pv->trace_dy_valid = 1;
        }
    }
}

static int plot_viewer_rescale(UIPlotViewer *pv) {
    double ys1[LCD_W], ys2[LCD_W];
    uint8_t val1[LCD_W], val2[LCD_W];
    const char *sec = NULL;
    int num_d = 0;
    if (pv->deriv_overlay) {
        if (pv->deriv_is_sym && pv->deriv_expr[0] != '\0') sec = pv->deriv_expr;
        else num_d = 1;
    } else if (pv->has_expr2 && pv->expr2[0] != '\0') {
        sec = pv->expr2;
    }
    double ymin = pv->ymin, ymax = pv->ymax;
    if (!plot_sample_and_scale2(pv->expr, sec, num_d, pv->xmin, pv->xmax, LCD_W,
                                ys1, val1, (sec || num_d) ? ys2 : NULL,
                                (sec || num_d) ? val2 : NULL, &ymin, &ymax)) {
        return 0;
    }
    pv->ymin = ymin;
    pv->ymax = ymax;
    return 1;
}

int ui_open_plot_viewer2(UIState *ui, const char *expr1, const char *expr2,
                         double xmin, double xmax) {
    if (!ui || !expr1 || expr1[0] == '\0') return 0;
    if (xmax <= xmin) { xmin = -10.0; xmax = 10.0; }

    double ys1[LCD_W], ys2[LCD_W];
    uint8_t val1[LCD_W], val2[LCD_W];
    int has2 = (expr2 != NULL && expr2[0] != '\0') ? 1 : 0;
    double ymin = -1.0, ymax = 1.0;
    if (!plot_sample_and_scale2(expr1, has2 ? expr2 : NULL, 0, xmin, xmax, LCD_W,
                                ys1, val1, has2 ? ys2 : NULL, has2 ? val2 : NULL,
                                &ymin, &ymax)) {
        return 0;
    }

    UIPlotViewer *pv = &ui->plot_view;
    memset(pv, 0, sizeof(*pv));
    snprintf(pv->expr, sizeof(pv->expr), "%.71s", expr1);
    pv->has_expr2 = has2;
    if (has2) {
        snprintf(pv->expr2, sizeof(pv->expr2), "%.71s", expr2);
    }
    pv->xmin = xmin;
    pv->xmax = xmax;
    pv->ymin = ymin;
    pv->ymax = ymax;
    pv->show_grid = 1;
    pv->coord_mode = 0;
    pv->active = 1;
    ui->active_tab = UI_TAB_PLOT;
    ui->notes_view.active = 0;
    ui->menu_open = 0;
    ui->popup_mode = UI_POPUP_NONE;
    ui_plot_viewer_trace(ui, LCD_W / 2);
    return 1;
}

int ui_open_plot_viewer(UIState *ui, const char *expr, double xmin, double xmax) {
    return ui_open_plot_viewer2(ui, expr, NULL, xmin, xmax);
}

void ui_plot_viewer_zoom(UIState *ui, double factor) {
    if (!ui || !ui->plot_view.active || factor <= 0.0) return;
    UIPlotViewer *pv = &ui->plot_view;
    double cx = pv->trace_valid ? pv->trace_x : (0.5 * (pv->xmin + pv->xmax));
    double half_w = 0.5 * (pv->xmax - pv->xmin) * factor;
    if (half_w < 1e-5) half_w = 1e-5;
    if (half_w > 1e6)  half_w = 1e6;

    double old_xmin = pv->xmin, old_xmax = pv->xmax;
    pv->xmin = cx - half_w;
    pv->xmax = cx + half_w;
    if (plot_viewer_rescale(pv)) {
        ui_plot_viewer_trace(ui, LCD_W / 2);
    } else {
        pv->xmin = old_xmin;
        pv->xmax = old_xmax;
    }
}

void ui_plot_viewer_pan(UIState *ui, double frac) {
    if (!ui || !ui->plot_view.active) return;
    UIPlotViewer *pv = &ui->plot_view;
    double span = pv->xmax - pv->xmin;
    double shift = frac * span;
    double old_xmin = pv->xmin, old_xmax = pv->xmax;
    pv->xmin += shift;
    pv->xmax += shift;
    if (plot_viewer_rescale(pv)) {
        ui_plot_viewer_trace(ui, pv->cursor_px);
    } else {
        pv->xmin = old_xmin;
        pv->xmax = old_xmax;
    }
}

void ui_plot_viewer_toggle_deriv(UIState *ui) {
    if (!ui || !ui->plot_view.active) return;
    UIPlotViewer *pv = &ui->plot_view;
    pv->deriv_overlay = !pv->deriv_overlay;
    if (pv->deriv_overlay) {
        pv->deriv_expr[0] = '\0';
        pv->deriv_is_sym = 0;
        char cmd[128], res[UI_CALC_RES_CAP];
        snprintf(cmd, sizeof(cmd), "diff(%s, x)", pv->expr);
        if (cas_eval(cmd, res, sizeof(res)) && ui_can_plot(res)) {
            snprintf(pv->deriv_expr, sizeof(pv->deriv_expr), "%.71s", res);
            pv->deriv_is_sym = 1;
        }
    }
    plot_viewer_rescale(pv);
    ui_plot_viewer_trace(ui, pv->cursor_px);
}

void ui_plot_viewer_close(UIState *ui) {
    if (!ui) return;
    ui->plot_view.active = 0;
    if (ui->active_tab == UI_TAB_PLOT) {
        ui->active_tab = UI_TAB_CHAT;
    }
}

int ui_open_latest_plot(UIState *ui) {
    if (!ui) return 0;
    for (int i = ui->msg_count - 1; i >= 0; i--) {
        if (ui->msgs[i].is_ai && ui->msgs[i].plot.active) {
            const UIPlotEntry *pl = &ui->msgs[i].plot;
            return ui_open_plot_viewer2(ui, pl->expr,
                                        pl->has_expr2 ? pl->expr2 : NULL,
                                        pl->xmin, pl->xmax);
        }
    }
    return 0;
}

static void render_plot_viewer(UIState *ui) {
    const UIPlotViewer *pv = &ui->plot_view;
    const int hud_y = HEADER_H; /* 24 */
    const int top_h = 48;       /* 24px persistent tab bar + 24px plot HUD */
    const int bot_y = CHAT_BOTTOM; /* 216 */
    const int gh = bot_y - top_h;  /* 168 px */

    for (int i = 0; i < LCD_W * LCD_H; i++) {
        ui->fb[i] = COL_BG;
    }

    render_header(ui);

    /* Compact 24px Plot HUD under top tab bar */
    fill_rect(ui->fb, 0, hud_y, LCD_W, 23, COL_CHROME, hud_y, top_h);
    fill_rect(ui->fb, 0, top_h - 1, LCD_W, 1, COL_HAIRLINE, hud_y, top_h);

    char pexpr[80], pexpr2[80], hud1[64], hud2[72];
    ui_pretty_print_math(pv->expr, pexpr, sizeof(pexpr));
    draw_text(ui->fb, 8, hud_y + 3, pexpr, COL_ACCENT, hud_y, top_h);
    int e1_end = 8 + text_display_len(pexpr) * FONT_CELL_W + 8;
    if (pv->deriv_overlay) {
        draw_text(ui->fb, e1_end, hud_y + 3, "f'(x)", COL_TEXT_SEC, hud_y, top_h);
    } else if (pv->has_expr2 && pv->expr2[0] != '\0') {
        ui_pretty_print_math(pv->expr2, pexpr2, sizeof(pexpr2));
        snprintf(hud1, sizeof(hud1), "%.14s", pexpr2);
        draw_text(ui->fb, e1_end, hud_y + 3, hud1, COL_TEXT_SEC, hud_y, top_h);
    }

    if (pv->near_root) {
        char rs[20], zbuf[32];
        nspire_format_num(pv->root_x, rs, sizeof(rs));
        snprintf(zbuf, sizeof(zbuf), "Zero x=%.10s", rs);
        int zw = text_display_len(zbuf) * FONT_CELL_W;
        draw_text(ui->fb, LCD_W - zw - 8, hud_y + 3, zbuf, COL_OK, hud_y, top_h);
    }

    if (pv->coord_mode == 0) {
        char xs[20], ys[20], y2s[20];
        nspire_format_num(pv->trace_x, xs, sizeof(xs));
        if (pv->trace_valid) {
            nspire_format_num(pv->trace_y, ys, sizeof(ys));
        } else {
            snprintf(ys, sizeof(ys), "ERR");
        }
        if (pv->deriv_overlay) {
            if (pv->trace_dy_valid) nspire_format_num(pv->trace_dy, y2s, sizeof(y2s));
            else snprintf(y2s, sizeof(y2s), "ERR");
            snprintf(hud2, sizeof(hud2), "x %.8s  y %.8s  y' %.8s", xs, ys, y2s);
        } else if (pv->has_expr2) {
            if (pv->trace_y2_valid) nspire_format_num(pv->trace_y2, y2s, sizeof(y2s));
            else snprintf(y2s, sizeof(y2s), "ERR");
            snprintf(hud2, sizeof(hud2), "x %.8s  y1 %.8s  y2 %.8s", xs, ys, y2s);
        } else {
            snprintf(hud2, sizeof(hud2), "x %.12s   y %.12s", xs, ys);
        }
    } else {
        char x0s[16], x1s[16], y0s[16], y1s[16];
        nspire_format_num(pv->xmin, x0s, sizeof(x0s));
        nspire_format_num(pv->xmax, x1s, sizeof(x1s));
        nspire_format_num(pv->ymin, y0s, sizeof(y0s));
        nspire_format_num(pv->ymax, y1s, sizeof(y1s));
        snprintf(hud2, sizeof(hud2), "X[%.8s,%.8s] Y[%.8s,%.8s]", x0s, x1s, y0s, y1s);
    }
    draw_text(ui->fb, 8, hud_y + 13, hud2, COL_TEXT, hud_y, top_h);

    /* Subtle neutral gridlines */
    if (pv->show_grid) {
        for (int gx = 1; gx < 6; gx++) {
            int x = (LCD_W * gx) / 6;
            for (int yy = top_h; yy < bot_y; yy++) {
                ui->fb[yy * LCD_W + x] = COL_PLOT_GRID;
            }
        }
        for (int gy = 1; gy < 4; gy++) {
            int y = top_h + (gh * gy) / 4;
            fill_span(ui->fb, y, 0, LCD_W - 1, COL_PLOT_GRID, top_h, bot_y);
        }
    }

    /* X (y=0) and Y (x=0) axes + numeric tick labels */
    int zy = -1, zx = -1;
    if (pv->ymin <= 0.0 && pv->ymax >= 0.0) {
        double yn = (0.0 - pv->ymin) / (pv->ymax - pv->ymin);
        zy = top_h + (int)round((double)(gh - 1) * (1.0 - yn));
        if (zy >= top_h && zy < bot_y) {
            fill_span(ui->fb, zy, 0, LCD_W - 1, COL_PLOT_AXIS, top_h, bot_y);
        }
    }
    if (pv->xmin <= 0.0 && pv->xmax >= 0.0) {
        double xn = (0.0 - pv->xmin) / (pv->xmax - pv->xmin);
        zx = (int)round((double)(LCD_W - 1) * xn);
        if (zx >= 0 && zx < LCD_W) {
            for (int yy = top_h; yy < bot_y; yy++) {
                ui->fb[yy * LCD_W + zx] = COL_PLOT_AXIS;
            }
        }
    }
    {
        char tmin[12], tmax[12], tymin[12], tymax[12];
        nspire_format_num(pv->xmin, tmin, sizeof(tmin));
        nspire_format_num(pv->xmax, tmax, sizeof(tmax));
        nspire_format_num(pv->ymin, tymin, sizeof(tymin));
        nspire_format_num(pv->ymax, tymax, sizeof(tymax));
        int ly = (zy >= top_h && zy < bot_y - 12) ? (zy + 3) : (bot_y - 10);
        int lx = (zx >= 0 && zx < LCD_W - 36) ? (zx + 4) : 4;
        draw_text(ui->fb, 4, ly, tmin, COL_TEXT_MUTED, top_h, bot_y);
        int tmax_w = (int)strlen(tmax) * FONT_CELL_W;
        draw_text(ui->fb, LCD_W - tmax_w - 4, ly, tmax, COL_TEXT_MUTED, top_h, bot_y);
        draw_text(ui->fb, lx, top_h + 3, tymax, COL_TEXT_MUTED, top_h, bot_y);
        draw_text(ui->fb, lx, bot_y - 10, tymin, COL_TEXT_MUTED, top_h, bot_y);
    }

    double span = pv->ymax - pv->ymin;
    if (fabs(span) < 1e-12) span = 1.0;

    /* Secondary curve or f'(x) overlay (quiet dashed neutral COL_PLOT_CURVE2) */
    if (pv->deriv_overlay || (pv->has_expr2 && pv->expr2[0] != '\0')) {
        double dx_pix = (pv->xmax - pv->xmin) / (double)(LCD_W - 1);
        int px2 = -1, py2 = -1;
        for (int i = 0; i < LCD_W; i++) {
            double xv = pv->xmin + dx_pix * (double)i;
            int e2 = 0;
            double y2 = pv->deriv_overlay
                        ? eval_deriv_point(pv, xv, dx_pix, &e2)
                        : nspire_eval_expr(pv->expr2, xv, 1, &e2);
            if (e2 != 0 || !isfinite(y2)) {
                px2 = -1;
                py2 = -1;
                continue;
            }
            double norm2 = (y2 - pv->ymin) / span;
            if (norm2 < -0.15 || norm2 > 1.15) {
                px2 = -1;
                py2 = -1;
                continue;
            }
            int cur_y = top_h + (int)round((double)(gh - 1) * (1.0 - norm2));
            if ((i % 6) < 4) {
                if (px2 >= 0) {
                    int dy = cur_y - py2;
                    if (dy < 0) dy = -dy;
                    if (dy <= gh / 2) {
                        draw_line_clipped(ui->fb, px2, py2, i, cur_y, COL_PLOT_CURVE2,
                                          0, LCD_W, top_h, bot_y);
                    }
                } else if (cur_y >= top_h && cur_y < bot_y) {
                    ui->fb[cur_y * LCD_W + i] = COL_PLOT_CURVE2;
                }
                px2 = i;
            } else {
                px2 = -1;
            }
            py2 = cur_y;
        }
    }

    /* Primary curve (carries the single Instrument Teal accent, 2px crisp) */
    int prev_x = -1, prev_y = -1;
    for (int i = 0; i < LCD_W; i++) {
        double xv = pv->xmin + (pv->xmax - pv->xmin) * ((double)i / (double)(LCD_W - 1));
        int err = 0;
        double yv = nspire_eval_expr(pv->expr, xv, 1, &err);
        if (err != 0 || !isfinite(yv)) {
            prev_x = -1;
            prev_y = -1;
            continue;
        }
        double norm = (yv - pv->ymin) / span;
        if (norm < -0.15 || norm > 1.15) {
            prev_x = -1;
            prev_y = -1;
            continue;
        }
        int cur_y = top_h + (int)round((double)(gh - 1) * (1.0 - norm));
        if (prev_x >= 0) {
            int dy = cur_y - prev_y;
            if (dy < 0) dy = -dy;
            if (dy <= gh / 2) {
                draw_line_clipped(ui->fb, prev_x, prev_y, i, cur_y, COL_PLOT_CURVE,
                                  0, LCD_W, top_h, bot_y);
                draw_line_clipped(ui->fb, prev_x, prev_y + 1, i, cur_y + 1, COL_PLOT_CURVE,
                                  0, LCD_W, top_h, bot_y);
            }
        } else if (cur_y >= top_h && cur_y < bot_y) {
            ui->fb[cur_y * LCD_W + i] = COL_PLOT_CURVE;
        }
        prev_x = i;
        prev_y = cur_y;
    }

    /* Quiet dashed vertical trace crosshair & square markers */
    int cx = pv->cursor_px;
    if (cx < 0) cx = 0;
    if (cx >= LCD_W) cx = LCD_W - 1;
    for (int yy = top_h; yy < bot_y; yy += 4) {
        ui->fb[yy * LCD_W + cx] = COL_TEXT_MUTED;
        if (yy + 1 < bot_y) ui->fb[(yy + 1) * LCD_W + cx] = COL_TEXT_MUTED;
    }
    if (pv->trace_valid) {
        double norm = (pv->trace_y - pv->ymin) / span;
        int cy = top_h + (int)round((double)(gh - 1) * (1.0 - norm));
        if (cy >= top_h && cy < bot_y) {
            fill_rect(ui->fb, cx - 2, cy - 2, 5, 5, COL_ACCENT, top_h, bot_y);
        }
    }
    if ((pv->deriv_overlay && pv->trace_dy_valid) || (!pv->deriv_overlay && pv->has_expr2 && pv->trace_y2_valid)) {
        double yv2 = pv->deriv_overlay ? pv->trace_dy : pv->trace_y2;
        double norm2 = (yv2 - pv->ymin) / span;
        int cy2 = top_h + (int)round((double)(gh - 1) * (1.0 - norm2));
        if (cy2 >= top_h && cy2 < bot_y) {
            fill_rect(ui->fb, cx - 2, cy2 - 2, 4, 4, COL_TEXT, top_h, bot_y);
        }
    }

    /* Keycap strip footer */
    fill_rect(ui->fb, 0, bot_y, LCD_W, 1, COL_HAIRLINE, bot_y, LCD_H);
    fill_rect(ui->fb, 0, bot_y + 1, LCD_W, INPUT_H - 1, COL_CHROME, bot_y, LCD_H);
    int kx = 6;
    static const char *const keys[5]   = { "</>", "Sh", "+/-", "D", "ESC" };
    static const char *const labels[5] = { "Trk", "Pan", "Zm", "f'", "Chat" };
    for (int i = 0; i < 5; i++) {
        kx += draw_keycap(ui->fb, kx, bot_y + 6, keys[i], bot_y, LCD_H) + 3;
        draw_text_prop(ui->fb, kx, bot_y + 9, labels[i], COL_TEXT_MUTED, 0, bot_y, LCD_H);
        kx += text_prop_width(labels[i], 0) + 9;
    }
}

/* =========================================================================
 * Notes Tab (Scrollable Saved Notes Viewer under Top Tab Bar)
 * ========================================================================= */

#define NOTES_COLS       50
#define NOTES_VIS_LINES  17

static int notes_walk_lines(const char *text, int start_line, int max_draw,
                            uint16_t *fb, int draw) {
    if (!text) return 0;
    const char *p = text;
    int line_no = 0;
    int drawn = 0;
    char lbuf[NOTES_COLS + 1];

    while (*p != '\0') {
        int col = 0;
        const char *lstart = p;
        int last_space = -1;
        while (*p != '\0' && *p != '\n' && col < NOTES_COLS) {
            if (*p == '\r') { p++; continue; }
            if (*p == ' ') last_space = col;
            lbuf[col++] = *p++;
        }
        if (*p != '\0' && *p != '\n' && col == NOTES_COLS && last_space > 8) {
            int back = col - last_space - 1;
            p -= back;
            col = last_space;
        }
        if (*p == '\n') p++;
        lbuf[col] = '\0';

        if (draw && line_no >= start_line && drawn < max_draw) {
            draw_text(fb, 8, 46 + drawn * 10, lbuf, COL_TEXT_SEC, 44, CHAT_BOTTOM);
            drawn++;
        }
        line_no++;
        if (p == lstart) break;
    }
    return line_no;
}

void ui_open_notes_viewer(UIState *ui, const char *title, const char *text) {
    if (!ui) return;
    UINotesViewer *nv = &ui->notes_view;
    nv->text = text ? text : "";
    snprintf(nv->title, sizeof(nv->title), "%.47s",
             (title && title[0] != '\0') ? title : "Saved Notes");
    nv->scroll_line = 0;
    nv->total_lines = notes_walk_lines(nv->text, 0, 0, ui->fb, 0);
    nv->active = 1;
    ui->active_tab = UI_TAB_NOTES;
    ui->plot_view.active = 0;
    ui->menu_open = 0;
    ui->popup_mode = UI_POPUP_NONE;
}

void ui_notes_viewer_scroll(UIState *ui, int delta_lines) {
    if (!ui || !ui->notes_view.active) return;
    UINotesViewer *nv = &ui->notes_view;
    int max_scroll = (nv->total_lines > NOTES_VIS_LINES)
                     ? (nv->total_lines - NOTES_VIS_LINES)
                     : 0;
    nv->scroll_line += delta_lines;
    if (nv->scroll_line < 0) nv->scroll_line = 0;
    if (nv->scroll_line > max_scroll) nv->scroll_line = max_scroll;
}

void ui_notes_viewer_close(UIState *ui) {
    if (!ui) return;
    ui->notes_view.active = 0;
    if (ui->active_tab == UI_TAB_NOTES) {
        ui->active_tab = UI_TAB_CHAT;
    }
}

static void render_notes_viewer(UIState *ui) {
    const UINotesViewer *nv = &ui->notes_view;
    for (int i = 0; i < LCD_W * LCD_H; i++) {
        ui->fb[i] = COL_BG;
    }

    render_header(ui);

    /* 20px sub-header */
    fill_rect(ui->fb, 0, HEADER_H, LCD_W, 19, COL_CHROME, HEADER_H, 44);
    fill_rect(ui->fb, 0, 43, LCD_W, 1, COL_HAIRLINE, HEADER_H, 44);
    draw_text_prop(ui->fb, 8, HEADER_H + 6, nv->title, COL_TEXT, 1, HEADER_H, 44);

    char ind[32];
    int total = (nv->total_lines > 0) ? nv->total_lines : 1;
    snprintf(ind, sizeof(ind), "L%d/%d", nv->scroll_line + 1, total);
    int iw = (int)strlen(ind) * FONT_CELL_W;
    draw_text(ui->fb, LCD_W - iw - 8, HEADER_H + 6, ind, COL_TEXT_MUTED, HEADER_H, 44);

    notes_walk_lines(nv->text, nv->scroll_line, NOTES_VIS_LINES, ui->fb, 1);

    if (nv->total_lines > NOTES_VIS_LINES) {
        int track_h = 166;
        int bar_h = (track_h * NOTES_VIS_LINES) / nv->total_lines;
        if (bar_h < 12) bar_h = 12;
        int max_s = nv->total_lines - NOTES_VIS_LINES;
        int bar_y = 46 + ((track_h - bar_h) * nv->scroll_line) / max_s;
        fill_rect(ui->fb, LCD_W - 4, bar_y, 2, bar_h, COL_TEXT_MUTED, 44, CHAT_BOTTOM);
    }

    /* Footer keycaps */
    fill_rect(ui->fb, 0, CHAT_BOTTOM, LCD_W, 1, COL_HAIRLINE, CHAT_BOTTOM, LCD_H);
    fill_rect(ui->fb, 0, CHAT_BOTTOM + 1, LCD_W, INPUT_H - 1, COL_CHROME, CHAT_BOTTOM, LCD_H);
    int kx = 8;
    kx += draw_keycap(ui->fb, kx, CHAT_BOTTOM + 6, "Up/Dn", CHAT_BOTTOM, LCD_H) + 3;
    draw_text_prop(ui->fb, kx, CHAT_BOTTOM + 9, "Scroll", COL_TEXT_MUTED, 0, CHAT_BOTTOM, LCD_H);
    kx += text_prop_width("Scroll", 0) + 12;
    kx += draw_keycap(ui->fb, kx, CHAT_BOTTOM + 6, "^S", CHAT_BOTTOM, LCD_H) + 3;
    draw_text_prop(ui->fb, kx, CHAT_BOTTOM + 9, "Save", COL_TEXT_MUTED, 0, CHAT_BOTTOM, LCD_H);
    kx += text_prop_width("Save", 0) + 12;
    kx += draw_keycap(ui->fb, kx, CHAT_BOTTOM + 6, "ESC", CHAT_BOTTOM, LCD_H) + 3;
    draw_text_prop(ui->fb, kx, CHAT_BOTTOM + 9, "Chat", COL_TEXT_MUTED, 0, CHAT_BOTTOM, LCD_H);
}

/* =========================================================================
 * Tools Tab (Unslopped Aligned Launcher Rows + Quiet Hardware Summary)
 * ========================================================================= */

typedef struct {
    const char *title_en;
    const char *sub_en;
    const char *title_fr;
    const char *sub_fr;
    const char *keycap;
    const char *insert_text;
    UIAction    action;
} ToolRow;

#define UI_TOOLS_COUNT 8

static const ToolRow TOOLS_LIST[UI_TOOLS_COUNT] = {
    {"Direct math",     "= 9 / 0.03",                "Calcul direct",   "= 9 / 0.03",                "=",      "= ",     UI_ACT_NONE},
    {"Symbolic CAS",    "diff, integrate, lim",      "CAS symbolique",  "diff, integrate, lim",      "cas",    "cas ",   UI_ACT_NONE},
    {"Base converter",  "bin, hex, oct, dec (0 ms)", "Convertir base",  "bin, hex, oct, dec (0 ms)", "dec",    "= dec ", UI_ACT_NONE},
    {"Device profiler", "32-token SP804 timings",    "Profileur bench", "Mesure SP804 32 tokens",    "/bench", NULL,     UI_ACT_BENCH},
    {"Save session",    "Notes ZIP + CRC32 state",   "Sauver session",  "Notes ZIP + etat CRC32",    "^S",     NULL,     UI_ACT_EXPORT},
    {"Load session",    "Restore saved snapshot",    "Charger session", "Restaurer sauvegarde",      "/load",  NULL,     UI_ACT_LOAD_SESSION},
    {"Switch EN / FR",  "Toggle language pack",      "Langue EN / FR",  "Basculer pack langue",      "TAB",    NULL,     UI_ACT_SWITCH_LANG},
    {"Clear chat",      "Reset history & KV cache",  "Effacer chat",    "Vider historique & KV",     "DOC",    NULL,     UI_ACT_CLEAR}
};

void ui_set_tab(UIState *ui, UITab tab, UIAction *out_act) {
    if (out_act) *out_act = UI_ACT_NONE;
    if (!ui) return;
    ui->menu_open = 0;
    ui->popup_mode = UI_POPUP_NONE;
    if (tab == UI_TAB_CHAT) {
        ui->plot_view.active = 0;
        ui->notes_view.active = 0;
        ui->active_tab = UI_TAB_CHAT;
    } else if (tab == UI_TAB_PLOT) {
        ui->notes_view.active = 0;
        if (!ui_open_latest_plot(ui)) {
            ui_open_plot_viewer(ui, "sin(x)", -6.0, 6.0);
        }
        ui->active_tab = UI_TAB_PLOT;
    } else if (tab == UI_TAB_NOTES) {
        ui->plot_view.active = 0;
        ui->active_tab = UI_TAB_NOTES;
        if (out_act) *out_act = UI_ACT_VIEW_NOTES;
    } else if (tab == UI_TAB_TOOLS) {
        ui->plot_view.active = 0;
        ui->notes_view.active = 0;
        ui->active_tab = UI_TAB_TOOLS;
    }
}

static void execute_selected_tool(UIState *ui, UIAction *out_act) {
    int idx = ui->tools_sel;
    if (idx < 0 || idx >= UI_TOOLS_COUNT) return;
    const ToolRow *tr = &TOOLS_LIST[idx];
    if (tr->insert_text != NULL) {
        ui->active_tab = UI_TAB_CHAT;
        ui_insert_text(ui, tr->insert_text, -1);
    } else {
        ui->active_tab = UI_TAB_CHAT;
        if (out_act) *out_act = tr->action;
    }
}

static void render_tools_view(UIState *ui) {
    for (int i = 0; i < LCD_W * LCD_H; i++) {
        ui->fb[i] = COL_BG;
    }
    render_header(ui);

    for (int i = 0; i < UI_TOOLS_COUNT; i++) {
        const ToolRow *tr = &TOOLS_LIST[i];
        int y = 28 + i * 19;
        int sel = (i == ui->tools_sel);
        if (sel) {
            draw_round_rect(ui->fb, 8, y, 304, 18, 2, COL_RAISED, COL_ACCENT, CHAT_TOP, CHAT_BOTTOM);
        } else {
            fill_rect(ui->fb, 12, y + 18, 296, 1, COL_HAIRLINE, CHAT_TOP, CHAT_BOTTOM);
        }
        const char *title = ui->is_fr ? tr->title_fr : tr->title_en;
        const char *sub   = ui->is_fr ? tr->sub_fr   : tr->sub_en;
        draw_text_prop(ui->fb, 16, y + 5, title,
                       sel ? COL_TEXT : COL_TEXT_SEC, sel ? 1 : 0, CHAT_TOP, CHAT_BOTTOM);
        draw_text_prop(ui->fb, 108, y + 5, sub, COL_TEXT_MUTED, 0, CHAT_TOP, CHAT_BOTTOM);
        int kw = text_display_len(tr->keycap) * FONT_CELL_W + 6;
        draw_keycap(ui->fb, 308 - kw, y + 2, tr->keycap, CHAT_TOP, CHAT_BOTTOM);
    }

    /* Quiet hardware status card */
    draw_round_rect(ui->fb, 8, 186, 304, 22, 3, COL_CARD, COL_HAIRLINE, CHAT_TOP, CHAT_BOTTOM);
    draw_text(ui->fb, 16, 193, ui->hw_info, COL_TEXT_MUTED, CHAT_TOP, CHAT_BOTTOM);

    /* Footer keycap strip */
    fill_rect(ui->fb, 0, CHAT_BOTTOM, LCD_W, 1, COL_HAIRLINE, CHAT_BOTTOM, LCD_H);
    fill_rect(ui->fb, 0, CHAT_BOTTOM + 1, LCD_W, INPUT_H - 1, COL_CHROME, CHAT_BOTTOM, LCD_H);
    int kx = 8;
    kx += draw_keycap(ui->fb, kx, CHAT_BOTTOM + 6, "Up/Dn", CHAT_BOTTOM, LCD_H) + 3;
    draw_text_prop(ui->fb, kx, CHAT_BOTTOM + 9, "Pick", COL_TEXT_MUTED, 0, CHAT_BOTTOM, LCD_H);
    kx += text_prop_width("Pick", 0) + 12;
    kx += draw_keycap(ui->fb, kx, CHAT_BOTTOM + 6, "Ent", CHAT_BOTTOM, LCD_H) + 3;
    draw_text_prop(ui->fb, kx, CHAT_BOTTOM + 9, "Run", COL_TEXT_MUTED, 0, CHAT_BOTTOM, LCD_H);
    kx += text_prop_width("Run", 0) + 12;
    kx += draw_keycap(ui->fb, kx, CHAT_BOTTOM + 6, "^</>", CHAT_BOTTOM, LCD_H) + 3;
    draw_text_prop(ui->fb, kx, CHAT_BOTTOM + 9, "Tabs", COL_TEXT_MUTED, 0, CHAT_BOTTOM, LCD_H);
}

void ui_render(UIState *ui) {
    if (ui->notes_view.active) {
        render_notes_viewer(ui);
        ui->frame_count++;
        lcd_blit(ui->fb, SCR_320x240_565);
        return;
    }
    if (ui->plot_view.active) {
        render_plot_viewer(ui);
        ui->frame_count++;
        lcd_blit(ui->fb, SCR_320x240_565);
        return;
    }
    if (ui->active_tab == UI_TAB_TOOLS && !ui->menu_open && ui->popup_mode == UI_POPUP_NONE) {
        render_tools_view(ui);
        ui->frame_count++;
        lcd_blit(ui->fb, SCR_320x240_565);
        return;
    }

    /* 1. Fill background */
    for (int i = 0; i < LCD_W * LCD_H; i++) {
        ui->fb[i] = COL_BG;
    }

    /* 2. Build notebook margin tags & measure total cell stack */
    char tags[UI_MAX_MSGS][16];
    int hs[UI_MAX_MSGS];
    int cell_num = 0;
    int total_h = 8;
    for (int i = 0; i < ui->msg_count; i++) {
        if (!ui->msgs[i].is_ai) {
            cell_num++;
            snprintf(tags[i], sizeof(tags[i]), "In[%d]", cell_num);
        } else if (cell_num == 0) {
            snprintf(tags[i], sizeof(tags[i]), "nAI");
        } else {
            snprintf(tags[i], sizeof(tags[i]), "Out%d", cell_num);
        }
        hs[i] = measure_or_draw_msg(ui->fb, &ui->msgs[i], 0, tags[i],
                                    ui->show_calc_drawer, 0, 0, 0);
        int gap = (i + 1 < ui->msg_count && !ui->msgs[i].is_ai && ui->msgs[i + 1].is_ai) ? 4 : 10;
        total_h += hs[i] + gap;
    }

    int view_h = CHAT_BOTTOM - CHAT_TOP;
    ui->max_scroll = (total_h > view_h) ? (total_h - view_h) : 0;
    if (ui->auto_scroll) {
        ui->scroll_y = ui->max_scroll;
    }
    if (ui->scroll_y < 0) ui->scroll_y = 0;
    if (ui->scroll_y > ui->max_scroll) ui->scroll_y = ui->max_scroll;

    /* 3. Draw visible notebook cells + subtle horizontal turn dividers */
    int cur_y = CHAT_TOP + 8 - ui->scroll_y;
    for (int i = 0; i < ui->msg_count; i++) {
        if (cur_y + hs[i] > CHAT_TOP && cur_y < CHAT_BOTTOM) {
            int is_foc = (ui->focus_msg_idx == i);
            int is_pin = (ui->reply_msg_idx == i);
            measure_or_draw_msg(ui->fb, &ui->msgs[i], cur_y, tags[i],
                                ui->show_calc_drawer, is_foc, is_pin, 1);
        }
        int paired = (i + 1 < ui->msg_count && !ui->msgs[i].is_ai && ui->msgs[i + 1].is_ai);
        int gap = paired ? 4 : 10;
        if (!paired && i + 1 < ui->msg_count) {
            int sep_y = cur_y + hs[i] + 4;
            fill_span(ui->fb, sep_y, 8, 311, COL_HAIRLINE, CHAT_TOP, CHAT_BOTTOM);
        }
        cur_y += hs[i] + gap;
    }

    /* Subtle scrollbar indicator when chat overflows viewport */
    if (ui->max_scroll > 0) {
        int bar_h = (view_h * view_h) / total_h;
        if (bar_h < 12) bar_h = 12;
        int track = view_h - bar_h - 4;
        int bar_y = CHAT_TOP + 2 + (track * ui->scroll_y) / ui->max_scroll;
        fill_rect(ui->fb, LCD_W - 3, bar_y, 2, bar_h, COL_HAIRLINE,
                  CHAT_TOP, CHAT_BOTTOM);
    }

    /* 4. Header, Input Bar, Optional STEM Menu, Popup, or Toast Banner */
    render_header(ui);
    render_input_bar(ui);
    if (ui->menu_open) {
        render_menu_overlay(ui);
    } else if (ui->popup_mode != UI_POPUP_NONE) {
        render_popup_grid(ui);
    }
    if (ui->toast_frames > 0 && ui->toast_text[0] != '\0') {
        int tlen = (int)strlen(ui->toast_text);
        int max_c = (LCD_W - 28) / FONT_CELL_W;
        const char *tptr = ui->toast_text;
        if (tlen > max_c) {
            tptr += (tlen - max_c);
            tlen = max_c;
        }
        int tw = tlen * FONT_CELL_W + 12;
        if (tw < 80) tw = 80;
        int tx = (LCD_W - tw) / 2;
        int ty = CHAT_BOTTOM - 22;
        draw_round_rect(ui->fb, tx, ty, tw, 17, 3,
                        COL_ACCENT_BG, COL_ACCENT, 0, LCD_H);
        draw_text(ui->fb, tx + 6, ty + 5, tptr, COL_ACCENT, 0, LCD_H);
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
    if (isKeyPressed(KEY_NSPIRE_S)) return ctrl ? 0 : (shift ? 'S' : 's');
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
    if (isKeyPressed(KEY_NSPIRE_MULTIPLY))   return ctrl ? 0 : (shift ? '"' : '*');
    if (isKeyPressed(KEY_NSPIRE_MINUS))      return ctrl ? '_' : (shift ? '<' : '-');
    if (isKeyPressed(KEY_NSPIRE_NEGATIVE))   return shift ? '_' : '-';
    if (isKeyPressed(KEY_NSPIRE_PLUS))       return shift ? '>' : '+';
    if (isKeyPressed(KEY_NSPIRE_EQU))        return ctrl ? 0 : (shift ? '|' : '=');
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

/* Capacitive touchpad sliding for smooth viewport scrolling and popup/menu selection. */
static void poll_touchpad_slide(UIState *ui, int cur_click, int *dirty, UIAction *out_act) {
    static int tp_was_contact = 0;
    static int last_tp_x = 0;
    static int last_tp_y = 0;
    static int accum_x = 0;
    static int accum_y = 0;
    static int prev_tp_pressed = 0;

    const touchpad_info_t *info = touchpad_getinfo();
    touchpad_report_t tp;
    memset(&tp, 0, sizeof(tp));
    if (!info || info->width == 0 || info->height == 0 || touchpad_scan(&tp) != 0) {
        tp_was_contact = 0;
        prev_tp_pressed = 0;
        return;
    }

    if (tp.contact && tp.pressed) {
        tp_was_contact = 1;
        last_tp_x = (int)tp.x;
        last_tp_y = (int)tp.y;
        accum_x = 0;
        accum_y = 0;
    } else if (tp.contact && !tp.pressed) {
        if (!tp_was_contact) {
            tp_was_contact = 1;
            last_tp_x = (int)tp.x;
            last_tp_y = (int)tp.y;
            accum_x = 0;
            accum_y = 0;
        } else {
            int dx = (int)tp.x - last_tp_x;
            int dy = (int)tp.y - last_tp_y;
            last_tp_x = (int)tp.x;
            last_tp_y = (int)tp.y;

            int abs_dx = (dx < 0) ? -dx : dx;
            int abs_dy = (dy < 0) ? -dy : dy;
            if (abs_dx + abs_dy >= 4) {
                if (ui->notes_view.active) {
                    int step_y = (int)info->height / 8;
                    if (step_y < 20) step_y = 20;
                    accum_y += dy;
                    while (accum_y <= -step_y) {
                        ui_notes_viewer_scroll(ui, 1);
                        accum_y += step_y;
                        *dirty = 1;
                    }
                    while (accum_y >= step_y) {
                        ui_notes_viewer_scroll(ui, -1);
                        accum_y -= step_y;
                        *dirty = 1;
                    }
                } else if (ui->plot_view.active) {
                    accum_x += dx;
                    int px = (accum_x * (LCD_W / 2)) / (int)info->width;
                    if (px != 0) {
                        accum_x -= (px * (int)info->width) / (LCD_W / 2);
                        ui_plot_viewer_trace(ui, ui->plot_view.cursor_px + px);
                        *dirty = 1;
                    }
                } else if (ui->active_tab == UI_TAB_TOOLS && !ui->menu_open && ui->popup_mode == UI_POPUP_NONE) {
                    int step_y = (int)info->height / 8;
                    if (step_y < 20) step_y = 20;
                    accum_y += dy;
                    while (accum_y <= -step_y) {
                        ui->tools_sel = (ui->tools_sel + 1) % UI_TOOLS_COUNT;
                        accum_y += step_y;
                        *dirty = 1;
                    }
                    while (accum_y >= step_y) {
                        ui->tools_sel = (ui->tools_sel + UI_TOOLS_COUNT - 1) % UI_TOOLS_COUNT;
                        accum_y -= step_y;
                        *dirty = 1;
                    }
                } else if (ui->menu_open) {
                    int step_y = (int)info->height / 9;
                    if (step_y < 20) step_y = 20;
                    accum_y += dy;
                    while (accum_y <= -step_y) {
                        ui->menu_sel = (ui->menu_sel + 1) % UI_MENU_ITEMS;
                        accum_y += step_y;
                        *dirty = 1;
                    }
                    while (accum_y >= step_y) {
                        ui->menu_sel = (ui->menu_sel + UI_MENU_ITEMS - 1) % UI_MENU_ITEMS;
                        accum_y -= step_y;
                        *dirty = 1;
                    }
                } else if (ui->popup_mode != UI_POPUP_NONE) {
                    int step_x = (int)info->width / 5;
                    int step_y = (int)info->height / 5;
                    if (step_x < 24) step_x = 24;
                    if (step_y < 24) step_y = 24;
                    accum_x += dx;
                    accum_y += dy;
                    while (accum_x >= step_x) {
                        ui_popup_move(ui, 1, 0);
                        accum_x -= step_x;
                        *dirty = 1;
                    }
                    while (accum_x <= -step_x) {
                        ui_popup_move(ui, -1, 0);
                        accum_x += step_x;
                        *dirty = 1;
                    }
                    while (accum_y <= -step_y) {
                        ui_popup_move(ui, 0, 1);
                        accum_y += step_y;
                        *dirty = 1;
                    }
                    while (accum_y >= step_y) {
                        ui_popup_move(ui, 0, -1);
                        accum_y -= step_y;
                        *dirty = 1;
                    }
                } else if (ui->max_scroll > 0) {
                    accum_y += dy;
                    int px = (accum_y * 180) / (int)info->height;
                    if (px != 0) {
                        accum_y -= (px * (int)info->height) / 180;
                        ui->scroll_y += px;
                        if (ui->scroll_y < 0) ui->scroll_y = 0;
                        if (ui->scroll_y >= ui->max_scroll) {
                            ui->scroll_y = ui->max_scroll;
                            ui->auto_scroll = 1;
                        } else {
                            ui->auto_scroll = 0;
                        }
                        *dirty = 1;
                    }
                }
            }
        }
    } else if (!tp.contact) {
        tp_was_contact = 0;
        accum_x = 0;
        accum_y = 0;
    }

    int cur_tp_pressed = tp.pressed ? 1 : 0;
    if (cur_tp_pressed && !prev_tp_pressed && !cur_click) {
        int in_center = ((int)tp.x > (int)info->width / 4) &&
                        ((int)tp.x < ((int)info->width * 3) / 4) &&
                        ((int)tp.y > (int)info->height / 4) &&
                        ((int)tp.y < ((int)info->height * 3) / 4);
        if (in_center) {
            if (ui->plot_view.active) {
                /* Center click closes full-screen plot or confirms in other views. */
            } else if (ui->menu_open) {
                int sel = ui->menu_sel;
                ui->menu_open = 0;
                ui_select_menu_item(ui, sel, out_act);
                *dirty = 1;
            } else if (ui->popup_mode != UI_POPUP_NONE) {
                ui_popup_confirm(ui);
                *dirty = 1;
            } else if (ui->active_tab == UI_TAB_TOOLS && !ui->menu_open) {
                execute_selected_tool(ui, out_act);
                *dirty = 1;
            } else if (ui->focus_msg_idx >= 0) {
                if (ui_toggle_pin_msg(ui, ui->focus_msg_idx)) {
                    *dirty = 1;
                }
            } else if (ui->input_len == 0) {
                int target = ui_find_visible_replyable(ui);
                if (target >= 0 && ui_toggle_pin_msg(ui, target)) {
                    *dirty = 1;
                }
            }
        }
    }
    prev_tp_pressed = cur_tp_pressed;
}

/* Poll TI-Nspire keys, handle edge-triggered shortcuts, popups, and touchpad sliding. */
UIAction ui_poll_input(UIState *ui, char *out_prompt, size_t out_cap) {
    static int prev_var = 0, prev_menu = 0, prev_tab = 0, prev_doc = 0;
    static int prev_esc = 0, prev_enter = 0, prev_click = 0;
    static int prev_up = 0, prev_down = 0, prev_left = 0, prev_right = 0;
    static int prev_trig = 0, prev_cat = 0, prev_flag = 0, prev_pi = 0;
    static int prev_eexp = 0, prev_tenx = 0, prev_squ = 0;
    static int prev_ii = 0, prev_cdiv = 0, prev_frac = 0;
    static int prev_cequ = 0, prev_cmul = 0, prev_cs = 0;
    static int prev_plus = 0, prev_minus = 0;
    static int prev_d = 0, prev_4 = 0, prev_6 = 0;
    static int prev_c1 = 0, prev_c2 = 0, prev_c3 = 0, prev_c4 = 0;
    static int wait_div_release = 0, wait_equ_release = 0, wait_mul_release = 0, wait_s_release = 0;
    static int wait_1_rel = 0, wait_2_rel = 0, wait_3_rel = 0, wait_4_rel = 0;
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
    int cur_flag = isKeyPressed(KEY_NSPIRE_FLAG) ? 1 : 0;
    int cur_pi = isKeyPressed(KEY_NSPIRE_PI) ? 1 : 0;
    int cur_eexp = isKeyPressed(KEY_NSPIRE_eEXP) ? 1 : 0;
    int cur_tenx = isKeyPressed(KEY_NSPIRE_TENX) ? 1 : 0;
    int cur_squ = isKeyPressed(KEY_NSPIRE_SQU) ? 1 : 0;
    int cur_ii = isKeyPressed(KEY_NSPIRE_II) ? 1 : 0;
    int cur_plus = isKeyPressed(KEY_NSPIRE_PLUS) ? 1 : 0;
    int cur_minus = (isKeyPressed(KEY_NSPIRE_MINUS) || isKeyPressed(KEY_NSPIRE_NEGATIVE)) ? 1 : 0;
    int cur_d = isKeyPressed(KEY_NSPIRE_D) ? 1 : 0;
    int cur_4 = isKeyPressed(KEY_NSPIRE_4) ? 1 : 0;
    int cur_6 = isKeyPressed(KEY_NSPIRE_6) ? 1 : 0;
    int raw_div = isKeyPressed(KEY_NSPIRE_DIVIDE) ? 1 : 0;
    int raw_equ = isKeyPressed(KEY_NSPIRE_EQU) ? 1 : 0;
    int raw_mul = isKeyPressed(KEY_NSPIRE_MULTIPLY) ? 1 : 0;
    int raw_s   = isKeyPressed(KEY_NSPIRE_S) ? 1 : 0;
    int raw_1   = isKeyPressed(KEY_NSPIRE_1) ? 1 : 0;
    int raw_2   = isKeyPressed(KEY_NSPIRE_2) ? 1 : 0;
    int raw_3   = isKeyPressed(KEY_NSPIRE_3) ? 1 : 0;
    int cur_cdiv = (cur_ctrl && raw_div) ? 1 : 0;
    int cur_cequ = (cur_ctrl && raw_equ) ? 1 : 0;
    int cur_cmul = (cur_ctrl && raw_mul) ? 1 : 0;
    int cur_cs   = (cur_ctrl && raw_s) ? 1 : 0;
    int cur_c1   = (cur_ctrl && raw_1) ? 1 : 0;
    int cur_c2   = (cur_ctrl && raw_2) ? 1 : 0;
    int cur_c3   = (cur_ctrl && raw_3) ? 1 : 0;
    int cur_c4   = (cur_ctrl && cur_4) ? 1 : 0;
    int cur_frac = isKeyPressed(KEY_NSPIRE_FRAC) ? 1 : 0;
    if (!raw_div) wait_div_release = 0;
    if (!raw_equ) wait_equ_release = 0;
    if (!raw_mul) wait_mul_release = 0;
    if (!raw_s)   wait_s_release = 0;
    if (!raw_1)   wait_1_rel = 0;
    if (!raw_2)   wait_2_rel = 0;
    if (!raw_3)   wait_3_rel = 0;
    if (!cur_4)   wait_4_rel = 0;
    int cur_char = poll_ascii_char(cur_shift, cur_ctrl);
    if ((wait_div_release && raw_div) ||
        (wait_equ_release && raw_equ) ||
        (wait_mul_release && raw_mul) ||
        (wait_s_release   && raw_s)   ||
        (wait_1_rel && raw_1) || (wait_2_rel && raw_2) ||
        (wait_3_rel && raw_3) || (wait_4_rel && cur_4) ||
        cur_c1 || cur_c2 || cur_c3 || cur_c4) {
        cur_char = 0;
    }

    int dirty = mod_changed;
    UIAction act = UI_ACT_NONE;

    if (ui->toast_frames > 0) {
        ui->toast_frames--;
        if (ui->toast_frames == 0) {
            ui->toast_text[0] = '\0';
            dirty = 1;
        }
    }

    /* Global persistent tab switching: Ctrl+Left/Right cycles, Ctrl+1..4 jumps directly. */
    if (!ui->generating && !ui->menu_open && ui->popup_mode == UI_POPUP_NONE) {
        if (cur_c1 && !prev_c1) {
            wait_1_rel = 1;
            ui_set_tab(ui, UI_TAB_CHAT, &act);
            dirty = 1;
        } else if (cur_c2 && !prev_c2) {
            wait_2_rel = 1;
            ui_set_tab(ui, UI_TAB_PLOT, &act);
            dirty = 1;
        } else if (cur_c3 && !prev_c3) {
            wait_3_rel = 1;
            ui_set_tab(ui, UI_TAB_NOTES, &act);
            dirty = 1;
        } else if (cur_c4 && !prev_c4) {
            wait_4_rel = 1;
            ui_set_tab(ui, UI_TAB_TOOLS, &act);
            dirty = 1;
        } else if (cur_ctrl && cur_left && !prev_left) {
            int next_t = (ui->active_tab + 3) % 4;
            ui_set_tab(ui, (UITab)next_t, &act);
            dirty = 1;
        } else if (cur_ctrl && cur_right && !prev_right) {
            int next_t = (ui->active_tab + 1) % 4;
            ui_set_tab(ui, (UITab)next_t, &act);
            dirty = 1;
        }
    }

    if (act != UI_ACT_NONE) {
        prev_var = cur_var; prev_menu = cur_menu; prev_tab = cur_tab; prev_doc = cur_doc;
        prev_esc = cur_esc; prev_enter = cur_enter; prev_click = cur_click;
        prev_up = cur_up; prev_down = cur_down; prev_left = cur_left; prev_right = cur_right;
        prev_plus = cur_plus; prev_minus = cur_minus; prev_cs = cur_cs;
        prev_d = cur_d; prev_4 = cur_4; prev_6 = cur_6;
        prev_c1 = cur_c1; prev_c2 = cur_c2; prev_c3 = cur_c3; prev_c4 = cur_c4;
        prev_char = 0;
        msleep(15);
        return act;
    }

    if (ui->active_tab == UI_TAB_TOOLS && !ui->menu_open && ui->popup_mode == UI_POPUP_NONE) {
        if (cur_esc && !prev_esc) {
            ui_set_tab(ui, UI_TAB_CHAT, NULL);
            dirty = 1;
        } else if (cur_up && !prev_up) {
            ui->tools_sel = (ui->tools_sel + UI_TOOLS_COUNT - 1) % UI_TOOLS_COUNT;
            dirty = 1;
        } else if (cur_down && !prev_down) {
            ui->tools_sel = (ui->tools_sel + 1) % UI_TOOLS_COUNT;
            dirty = 1;
        } else if ((cur_enter && !prev_enter) || (cur_click && !prev_click)) {
            execute_selected_tool(ui, &act);
            dirty = 1;
        }
        if (act == UI_ACT_NONE) poll_touchpad_slide(ui, cur_click, &dirty, &act);
        prev_var = cur_var; prev_menu = cur_menu; prev_tab = cur_tab; prev_doc = cur_doc;
        prev_esc = cur_esc; prev_enter = cur_enter; prev_click = cur_click;
        prev_up = cur_up; prev_down = cur_down; prev_left = cur_left; prev_right = cur_right;
        prev_plus = cur_plus; prev_minus = cur_minus; prev_cs = cur_cs;
        prev_d = cur_d; prev_4 = cur_4; prev_6 = cur_6;
        prev_c1 = cur_c1; prev_c2 = cur_c2; prev_c3 = cur_c3; prev_c4 = cur_c4;
        prev_char = 0;
        if (dirty && act == UI_ACT_NONE) ui_render(ui);
        msleep(15);
        return act;
    }

    if (ui->notes_view.active) {
        if (cur_esc && !prev_esc) {
            ui_notes_viewer_close(ui);
            dirty = 1;
        } else if (cur_cs && !prev_cs) {
            wait_s_release = 1;
            act = UI_ACT_EXPORT;
        } else if (cur_up) {
            if (!prev_up || (hold_ticks >= 8 && (hold_ticks % 2) == 0)) {
                ui_notes_viewer_scroll(ui, -1);
                dirty = 1;
            }
        } else if (cur_down) {
            if (!prev_down || (hold_ticks >= 8 && (hold_ticks % 2) == 0)) {
                ui_notes_viewer_scroll(ui, 1);
                dirty = 1;
            }
        }
        if (act == UI_ACT_NONE) poll_touchpad_slide(ui, cur_click, &dirty, &act);
        if ((cur_up && prev_up) || (cur_down && prev_down)) hold_ticks++;
        else hold_ticks = 0;
        prev_var = cur_var; prev_menu = cur_menu; prev_tab = cur_tab; prev_doc = cur_doc;
        prev_esc = cur_esc; prev_enter = cur_enter; prev_click = cur_click;
        prev_up = cur_up; prev_down = cur_down; prev_left = cur_left; prev_right = cur_right;
        prev_plus = cur_plus; prev_minus = cur_minus; prev_cs = cur_cs;
        prev_d = cur_d; prev_4 = cur_4; prev_6 = cur_6;
        prev_c1 = cur_c1; prev_c2 = cur_c2; prev_c3 = cur_c3; prev_c4 = cur_c4;
        prev_char = 0;
        if (dirty && act == UI_ACT_NONE) ui_render(ui);
        msleep(15);
        return act;
    }

    if (ui->plot_view.active) {
        if (cur_esc && !prev_esc) {
            ui_plot_viewer_close(ui);
            dirty = 1;
        } else if (cur_tab && !prev_tab) {
            ui->plot_view.show_grid = !ui->plot_view.show_grid;
            ui->plot_view.coord_mode = !ui->plot_view.coord_mode;
            dirty = 1;
        } else if (cur_d && !prev_d) {
            ui_plot_viewer_toggle_deriv(ui);
            dirty = 1;
        } else if ((cur_plus && !prev_plus) || (cur_up && !prev_up)) {
            ui_plot_viewer_zoom(ui, 0.5);
            dirty = 1;
        } else if ((cur_minus && !prev_minus) || (cur_down && !prev_down)) {
            ui_plot_viewer_zoom(ui, 2.0);
            dirty = 1;
        } else if ((cur_shift && cur_left && !prev_left) || (cur_4 && !prev_4)) {
            ui_plot_viewer_pan(ui, -0.25);
            dirty = 1;
        } else if ((cur_shift && cur_right && !prev_right) || (cur_6 && !prev_6)) {
            ui_plot_viewer_pan(ui, 0.25);
            dirty = 1;
        } else if (cur_left && !cur_shift && !cur_ctrl) {
            int step = (!prev_left) ? 2 : ((hold_ticks >= 10) ? 5 : 0);
            if (step > 0) {
                ui_plot_viewer_trace(ui, ui->plot_view.cursor_px - step);
                dirty = 1;
            }
        } else if (cur_right && !cur_shift && !cur_ctrl) {
            int step = (!prev_right) ? 2 : ((hold_ticks >= 10) ? 5 : 0);
            if (step > 0) {
                ui_plot_viewer_trace(ui, ui->plot_view.cursor_px + step);
                dirty = 1;
            }
        }
        poll_touchpad_slide(ui, cur_click, &dirty, &act);
        if ((cur_left && prev_left) || (cur_right && prev_right)) {
            hold_ticks++;
        } else {
            hold_ticks = 0;
        }
        prev_var = cur_var; prev_menu = cur_menu; prev_tab = cur_tab; prev_doc = cur_doc;
        prev_esc = cur_esc; prev_enter = cur_enter; prev_click = cur_click;
        prev_up = cur_up; prev_down = cur_down; prev_left = cur_left; prev_right = cur_right;
        prev_plus = cur_plus; prev_minus = cur_minus; prev_cs = cur_cs;
        prev_d = cur_d; prev_4 = cur_4; prev_6 = cur_6;
        prev_c1 = cur_c1; prev_c2 = cur_c2; prev_c3 = cur_c3; prev_c4 = cur_c4;
        prev_char = 0;
        if (dirty) ui_render(ui);
        msleep(15);
        return UI_ACT_NONE;
    }

    if (cur_cs && !prev_cs) {
        wait_s_release = 1;
        ui->menu_open = 0;
        ui->popup_mode = UI_POPUP_NONE;
        act = UI_ACT_EXPORT;
    }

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
        } else if (ui->reply_msg_idx >= 0 || ui->focus_msg_idx >= 0) {
            ui_clear_reply_pin(ui);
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
        } else if (((cur_cat && !prev_cat) || (cur_flag && !prev_flag) ||
                    (cur_cmul && !prev_cmul)) && ui->popup_mode == UI_POPUP_CAS) {
            if (cur_cmul) wait_mul_release = 1;
            ui_open_popup(ui, UI_POPUP_NONE);
            dirty = 1;
        } else if (cur_pi && !prev_pi && ui->popup_mode == UI_POPUP_CONST) {
            ui_open_popup(ui, UI_POPUP_NONE);
            dirty = 1;
        } else if (cur_cequ && !prev_cequ && ui->popup_mode == UI_POPUP_INEQ) {
            wait_equ_release = 1;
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
        /* Dedicated Scratchpad drop-down palettes & Ctrl math shortcuts */
        if (cur_trig && !prev_trig) {
            ui_open_popup(ui, UI_POPUP_TRIG);
            dirty = 1;
        } else if ((cur_cat && !prev_cat) || (cur_flag && !prev_flag) ||
                   (cur_cmul && !prev_cmul)) {
            if (cur_cmul) wait_mul_release = 1;
            ui_open_popup(ui, UI_POPUP_CAS);
            dirty = 1;
        } else if (cur_cequ && !prev_cequ) {
            wait_equ_release = 1;
            ui_open_popup(ui, UI_POPUP_INEQ);
            dirty = 1;
        } else if (cur_pi && !prev_pi) {
            ui_open_popup(ui, UI_POPUP_CONST);
            dirty = 1;
        } else if (cur_eexp && !prev_eexp) {
            ui_insert_text(ui, cur_ctrl ? "ln(" : (cur_shift ? "e^" : "exp("), -1);
            dirty = 1;
        } else if (cur_tenx && !prev_tenx) {
            ui_insert_text(ui, cur_ctrl ? "log(" : "10^", -1);
            dirty = 1;
        } else if (cur_squ && !prev_squ) {
            ui_insert_text(ui, cur_ctrl ? "\x80(" : "\x8C", -1);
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
            if (!prev_up) {
                if (!ui_step_focus_ai(ui, -1)) {
                    ui->scroll_y -= 24;
                    if (ui->scroll_y < 0) ui->scroll_y = 0;
                    ui->auto_scroll = (ui->scroll_y >= ui->max_scroll) ? 1 : 0;
                }
                dirty = 1;
            } else if (hold_ticks > 14) {
                ui->scroll_y -= 24;
                if (ui->scroll_y < 0) ui->scroll_y = 0;
                ui->auto_scroll = (ui->scroll_y >= ui->max_scroll) ? 1 : 0;
                dirty = 1;
            }
        } else if (cur_down) {
            if (!prev_down) {
                if (ui->focus_msg_idx >= 0) {
                    ui_step_focus_ai(ui, +1);
                } else {
                    ui->scroll_y += 24;
                    if (ui->scroll_y >= ui->max_scroll) {
                        ui->scroll_y = ui->max_scroll;
                        ui->auto_scroll = 1;
                    }
                }
                dirty = 1;
            } else if (hold_ticks > 14) {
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

        if (cur_click && !prev_click && act == UI_ACT_NONE) {
            if (ui->focus_msg_idx >= 0) {
                if (ui_toggle_pin_msg(ui, ui->focus_msg_idx)) {
                    dirty = 1;
                }
            } else if (ui->input_len == 0) {
                int target = ui_find_visible_replyable(ui);
                if (target >= 0 && ui_toggle_pin_msg(ui, target)) {
                    dirty = 1;
                }
            }
        }

        if (cur_enter && !prev_enter && ui->input_len == 0 && act == UI_ACT_NONE) {
            if (ui->focus_msg_idx >= 0) {
                const UIMsg *fm = &ui->msgs[ui->focus_msg_idx];
                if (fm->plot.active) {
                    ui_open_plot_viewer2(ui, fm->plot.expr,
                                         fm->plot.has_expr2 ? fm->plot.expr2 : NULL,
                                         fm->plot.xmin, fm->plot.xmax);
                    dirty = 1;
                } else if (ui_toggle_pin_msg(ui, ui->focus_msg_idx)) {
                    dirty = 1;
                }
            } else if (ui_open_latest_plot(ui)) {
                dirty = 1;
            }
        }

        if (cur_enter && !prev_enter && ui->input_len > 0) {
            snprintf(out_prompt, out_cap, "%s", ui->input);
            ui->input_len = 0;
            ui->input_cursor = 0;
            ui->input[0] = '\0';
            ui->focus_msg_idx = -1;
            ui->auto_scroll = 1;
            act = UI_ACT_SUBMIT;
            dirty = 1;
        }

        if (cur_char != 0) {
            int fire = (cur_char != prev_char) ||
                       (hold_ticks >= 18 && ((hold_ticks - 18) % 3) == 0);
            if (fire) {
                if (ui->focus_msg_idx >= 0) {
                    ui->focus_msg_idx = -1;
                    ui->auto_scroll = 1;
                    dirty = 1;
                }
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

    if (act == UI_ACT_NONE) {
        poll_touchpad_slide(ui, cur_click, &dirty, &act);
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
    prev_flag = cur_flag;
    prev_pi = cur_pi;
    prev_eexp = cur_eexp;
    prev_tenx = cur_tenx;
    prev_squ = cur_squ;
    prev_ii = cur_ii;
    prev_cdiv = cur_cdiv;
    prev_cequ = cur_cequ;
    prev_cmul = cur_cmul;
    prev_cs = cur_cs;
    prev_plus = cur_plus;
    prev_minus = cur_minus;
    prev_d = cur_d;
    prev_4 = cur_4;
    prev_6 = cur_6;
    prev_c1 = cur_c1;
    prev_c2 = cur_c2;
    prev_c3 = cur_c3;
    prev_c4 = cur_c4;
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
