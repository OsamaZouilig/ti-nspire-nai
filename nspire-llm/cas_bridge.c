/*
 * nAI v2.2 — Hybrid TI-Nspire CAS Bridge & Extended Real/Complex Evaluator
 *
 * Zero dynamic heap allocations inside the symbolic AST/CAS routines so
 * interactive evaluation and LLM <cas>...</cas> tool calls never fragment RAM.
 */

#include "cas_bridge.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(NSPIRE_HOST_TEST)
#include <os.h>
#include <lauxlib.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef M_E
#define M_E 2.71828182845904523536
#endif

/* =========================================================================
 * Shared ASCII Number Formatting & Sanitization
 * ========================================================================= */

void nspire_format_num(double val, char *buf, size_t cap) {
    if (!buf || cap == 0) {
        return;
    }
    if (!isfinite(val)) {
        snprintf(buf, cap, "ERR");
        return;
    }
    if (fabs(val) < 1e-11) {
        val = 0.0;
    }
    double rounded = round(val);
    if (fabs(val - rounded) < 1e-8 && fabs(rounded) < 1e15) {
        snprintf(buf, cap, "%.0f", rounded);
    } else {
        snprintf(buf, cap, "%.6g", val);
    }
}

static char *trim_ascii_inplace(char *s) {
    while (*s != '\0' && isspace((unsigned char)*s)) {
        s++;
    }
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1])) {
        s[--n] = '\0';
    }
    return s;
}

/* =========================================================================
 * Extended Real Math Evaluator (with variable `x`, trig, log, sqrt, pi, e)
 * ========================================================================= */

typedef struct {
    const char *p;
    double      x_val;
    int         has_x;
    int         err;
    int         depth;
} RealParser;

static void skip_ws_r(RealParser *rp) {
    while (*rp->p == ' ' || *rp->p == '\t' || *rp->p == '\n' || *rp->p == '\r') {
        rp->p++;
    }
}

static int ident_eq_ci(const char *s, size_t len, const char *lit) {
    size_t llen = strlen(lit);
    if (len != llen) {
        return 0;
    }
    for (size_t i = 0; i < len; i++) {
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)lit[i])) {
            return 0;
        }
    }
    return 1;
}

static int can_start_implicit_mul_r(const char *p, int has_x) {
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    if (*p == '(' || isdigit((unsigned char)*p) || *p == '.') {
        return 1;
    }
    if (!isalpha((unsigned char)*p)) {
        return 0;
    }
    const char *q = p;
    while (isalnum((unsigned char)*q) || *q == '_') {
        q++;
    }
    size_t n = (size_t)(q - p);
    if (has_x && n == 1 && (p[0] == 'x' || p[0] == 'X')) {
        return 1;
    }
    if (ident_eq_ci(p, n, "pi") || ident_eq_ci(p, n, "e") ||
        ident_eq_ci(p, n, "sin") || ident_eq_ci(p, n, "cos") ||
        ident_eq_ci(p, n, "tan") || ident_eq_ci(p, n, "asin") ||
        ident_eq_ci(p, n, "acos") || ident_eq_ci(p, n, "atan") ||
        ident_eq_ci(p, n, "sqrt") || ident_eq_ci(p, n, "abs") ||
        ident_eq_ci(p, n, "fabs") || ident_eq_ci(p, n, "ln") ||
        ident_eq_ci(p, n, "log") || ident_eq_ci(p, n, "exp") ||
        ident_eq_ci(p, n, "floor") || ident_eq_ci(p, n, "ceil")) {
        return 1;
    }
    return 0;
}

static double parse_expr_r(RealParser *rp);
static double parse_unary_r(RealParser *rp);

static double apply_builtin_fn_r(const char *name, size_t len, double arg, int *err) {
    if (ident_eq_ci(name, len, "sin"))   return sin(arg);
    if (ident_eq_ci(name, len, "cos"))   return cos(arg);
    if (ident_eq_ci(name, len, "tan"))   return tan(arg);
    if (ident_eq_ci(name, len, "asin"))  { if (arg < -1.0 || arg > 1.0) { *err = 3; return 0.0; } return asin(arg); }
    if (ident_eq_ci(name, len, "acos"))  { if (arg < -1.0 || arg > 1.0) { *err = 3; return 0.0; } return acos(arg); }
    if (ident_eq_ci(name, len, "atan"))  return atan(arg);
    if (ident_eq_ci(name, len, "sqrt"))  { if (arg < 0.0) { *err = 3; return 0.0; } return sqrt(arg); }
    if (ident_eq_ci(name, len, "abs") || ident_eq_ci(name, len, "fabs")) return fabs(arg);
    if (ident_eq_ci(name, len, "ln"))    { if (arg <= 0.0) { *err = 3; return 0.0; } return log(arg); }
    if (ident_eq_ci(name, len, "log"))   { if (arg <= 0.0) { *err = 3; return 0.0; } return log10(arg); }
    if (ident_eq_ci(name, len, "exp"))   return exp(arg);
    if (ident_eq_ci(name, len, "floor")) return floor(arg);
    if (ident_eq_ci(name, len, "ceil"))  return ceil(arg);
    *err = 1;
    return 0.0;
}

static double parse_primary_r(RealParser *rp) {
    skip_ws_r(rp);
    if (rp->err) {
        return 0.0;
    }

    if (*rp->p == '(') {
        if (++rp->depth > 40) {
            rp->err = 1;
            return 0.0;
        }
        rp->p++;
        double val = parse_expr_r(rp);
        skip_ws_r(rp);
        if (*rp->p != ')') {
            rp->err = 1;
            return 0.0;
        }
        rp->p++;
        rp->depth--;
        return val;
    }

    if (isdigit((unsigned char)*rp->p) || *rp->p == '.') {
        char *endptr = NULL;
        double val = strtod(rp->p, &endptr);
        if (endptr == rp->p) {
            rp->err = 1;
            return 0.0;
        }
        rp->p = endptr;
        return val;
    }

    if (isalpha((unsigned char)*rp->p) || *rp->p == '_') {
        const char *start = rp->p;
        while (isalnum((unsigned char)*rp->p) || *rp->p == '_') {
            rp->p++;
        }
        size_t len = (size_t)(rp->p - start);
        skip_ws_r(rp);

        if (*rp->p == '(') {
            if (++rp->depth > 40) {
                rp->err = 1;
                return 0.0;
            }
            rp->p++;
            double arg = parse_expr_r(rp);
            skip_ws_r(rp);
            if (*rp->p != ')') {
                rp->err = 1;
                return 0.0;
            }
            rp->p++;
            rp->depth--;
            if (rp->err) {
                return 0.0;
            }
            return apply_builtin_fn_r(start, len, arg, &rp->err);
        }

        if (rp->has_x && len == 1 && (start[0] == 'x' || start[0] == 'X')) {
            return rp->x_val;
        }
        if (ident_eq_ci(start, len, "pi")) {
            return M_PI;
        }
        if (ident_eq_ci(start, len, "e")) {
            return M_E;
        }
        rp->err = 1;
        return 0.0;
    }

    rp->err = 1;
    return 0.0;
}

static double parse_power_r(RealParser *rp) {
    double base = parse_primary_r(rp);
    skip_ws_r(rp);
    if (!rp->err && *rp->p == '^') {
        rp->p++;
        double exp_val = parse_unary_r(rp);
        if (!rp->err) {
            base = pow(base, exp_val);
            if (!isfinite(base)) {
                rp->err = 3;
            }
        }
    }
    return base;
}

static double parse_unary_r(RealParser *rp) {
    skip_ws_r(rp);
    if (rp->err) {
        return 0.0;
    }
    if (*rp->p == '+') {
        rp->p++;
        return parse_unary_r(rp);
    }
    if (*rp->p == '-') {
        rp->p++;
        return -parse_unary_r(rp);
    }
    return parse_power_r(rp);
}

static double parse_term_r(RealParser *rp) {
    double left = parse_unary_r(rp);
    for (;;) {
        skip_ws_r(rp);
        if (rp->err) {
            return 0.0;
        }
        char op = *rp->p;
        if (op == '*' || op == '/') {
            rp->p++;
            double right = parse_unary_r(rp);
            if (rp->err) {
                return 0.0;
            }
            if (op == '*') {
                left *= right;
            } else {
                if (right == 0.0) {
                    rp->err = 2;
                    return 0.0;
                }
                left /= right;
            }
        } else if (can_start_implicit_mul_r(rp->p, rp->has_x)) {
            double right = parse_unary_r(rp);
            if (rp->err) {
                return 0.0;
            }
            left *= right;
        } else {
            break;
        }
    }
    return left;
}

static double parse_expr_r(RealParser *rp) {
    double left = parse_term_r(rp);
    for (;;) {
        skip_ws_r(rp);
        if (rp->err) {
            return 0.0;
        }
        char op = *rp->p;
        if (op != '+' && op != '-') {
            break;
        }
        rp->p++;
        double right = parse_term_r(rp);
        if (rp->err) {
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

double nspire_eval_expr(const char *expr, double x_val, int has_x, int *err) {
    RealParser rp;
    rp.p = expr;
    rp.x_val = x_val;
    rp.has_x = has_x;
    rp.err = 0;
    rp.depth = 0;

    if (!expr) {
        if (err) *err = 1;
        return 0.0;
    }

    double val = parse_expr_r(&rp);
    skip_ws_r(&rp);
    if (!rp.err && *rp.p != '\0') {
        rp.err = 1;
    }
    if (!rp.err && !isfinite(val)) {
        rp.err = 3;
    }
    if (err) {
        *err = rp.err;
    }
    return rp.err ? 0.0 : val;
}

/* =========================================================================
 * Complex Number Evaluator (supports i, abs, angle, conj, real, imag, + - * / ^)
 * ========================================================================= */

typedef struct {
    double re;
    double im;
} Cplx;

typedef struct {
    const char *p;
    int         err;
    int         depth;
} CplxParser;

static Cplx c_add(Cplx a, Cplx b) { return (Cplx){a.re + b.re, a.im + b.im}; }
static Cplx c_sub(Cplx a, Cplx b) { return (Cplx){a.re - b.re, a.im - b.im}; }
static Cplx c_mul(Cplx a, Cplx b) {
    return (Cplx){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
static Cplx c_div(Cplx a, Cplx b, int *err) {
    double den = b.re * b.re + b.im * b.im;
    if (den == 0.0) {
        *err = 2;
        return (Cplx){0.0, 0.0};
    }
    return (Cplx){(a.re * b.re + a.im * b.im) / den,
                  (a.im * b.re - a.re * b.im) / den};
}
static double c_abs(Cplx a) { return hypot(a.re, a.im); }

static Cplx parse_expr_c(CplxParser *cp);
static Cplx parse_unary_c(CplxParser *cp);

static void skip_ws_c(CplxParser *cp) {
    while (*cp->p == ' ' || *cp->p == '\t' || *cp->p == '\n' || *cp->p == '\r') {
        cp->p++;
    }
}

static int can_start_implicit_mul_c(const char *p) {
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    if (*p == '(' || isdigit((unsigned char)*p) || *p == '.') {
        return 1;
    }
    return isalpha((unsigned char)*p) != 0;
}

static Cplx parse_primary_c(CplxParser *cp) {
    skip_ws_c(cp);
    if (cp->err) {
        return (Cplx){0.0, 0.0};
    }

    if (*cp->p == '(') {
        if (++cp->depth > 40) {
            cp->err = 1;
            return (Cplx){0.0, 0.0};
        }
        cp->p++;
        Cplx v = parse_expr_c(cp);
        skip_ws_c(cp);
        if (*cp->p != ')') {
            cp->err = 1;
            return (Cplx){0.0, 0.0};
        }
        cp->p++;
        cp->depth--;
        return v;
    }

    if (isdigit((unsigned char)*cp->p) || *cp->p == '.') {
        char *endptr = NULL;
        double v = strtod(cp->p, &endptr);
        if (endptr == cp->p) {
            cp->err = 1;
            return (Cplx){0.0, 0.0};
        }
        cp->p = endptr;
        return (Cplx){v, 0.0};
    }

    if (isalpha((unsigned char)*cp->p) || *cp->p == '_') {
        const char *start = cp->p;
        while (isalnum((unsigned char)*cp->p) || *cp->p == '_') {
            cp->p++;
        }
        size_t len = (size_t)(cp->p - start);
        skip_ws_c(cp);

        if (*cp->p == '(') {
            if (++cp->depth > 40) {
                cp->err = 1;
                return (Cplx){0.0, 0.0};
            }
            cp->p++;
            Cplx a = parse_expr_c(cp);
            skip_ws_c(cp);
            if (*cp->p != ')') {
                cp->err = 1;
                return (Cplx){0.0, 0.0};
            }
            cp->p++;
            cp->depth--;
            if (cp->err) {
                return (Cplx){0.0, 0.0};
            }
            if (ident_eq_ci(start, len, "abs"))   return (Cplx){c_abs(a), 0.0};
            if (ident_eq_ci(start, len, "angle") || ident_eq_ci(start, len, "arg")) {
                return (Cplx){atan2(a.im, a.re), 0.0};
            }
            if (ident_eq_ci(start, len, "conj"))  return (Cplx){a.re, -a.im};
            if (ident_eq_ci(start, len, "real"))  return (Cplx){a.re, 0.0};
            if (ident_eq_ci(start, len, "imag"))  return (Cplx){a.im, 0.0};
            if (ident_eq_ci(start, len, "sqrt")) {
                double r = c_abs(a);
                double th = atan2(a.im, a.re) * 0.5;
                double sr = sqrt(r);
                return (Cplx){sr * cos(th), sr * sin(th)};
            }
            if (ident_eq_ci(start, len, "exp")) {
                double er = exp(a.re);
                return (Cplx){er * cos(a.im), er * sin(a.im)};
            }
            if (fabs(a.im) < 1e-12) {
                return (Cplx){apply_builtin_fn_r(start, len, a.re, &cp->err), 0.0};
            }
            cp->err = 1;
            return (Cplx){0.0, 0.0};
        }

        if (len == 1 && (start[0] == 'i' || start[0] == 'I')) {
            return (Cplx){0.0, 1.0};
        }
        if (ident_eq_ci(start, len, "pi")) {
            return (Cplx){M_PI, 0.0};
        }
        if (ident_eq_ci(start, len, "e")) {
            return (Cplx){M_E, 0.0};
        }
        cp->err = 1;
        return (Cplx){0.0, 0.0};
    }

    cp->err = 1;
    return (Cplx){0.0, 0.0};
}

static Cplx parse_power_c(CplxParser *cp) {
    Cplx base = parse_primary_c(cp);
    skip_ws_c(cp);
    if (!cp->err && *cp->p == '^') {
        cp->p++;
        Cplx ex = parse_unary_c(cp);
        if (cp->err) {
            return (Cplx){0.0, 0.0};
        }
        if (fabs(ex.im) < 1e-12) {
            double r = c_abs(base);
            if (r == 0.0) {
                return (Cplx){(ex.re == 0.0) ? 1.0 : 0.0, 0.0};
            }
            double th = atan2(base.im, base.re);
            double rn = pow(r, ex.re);
            return (Cplx){rn * cos(ex.re * th), rn * sin(ex.re * th)};
        }
        cp->err = 1;
        return (Cplx){0.0, 0.0};
    }
    return base;
}

static Cplx parse_unary_c(CplxParser *cp) {
    skip_ws_c(cp);
    if (cp->err) return (Cplx){0.0, 0.0};
    if (*cp->p == '+') { cp->p++; return parse_unary_c(cp); }
    if (*cp->p == '-') {
        cp->p++;
        Cplx v = parse_unary_c(cp);
        return (Cplx){-v.re, -v.im};
    }
    return parse_power_c(cp);
}

static Cplx parse_term_c(CplxParser *cp) {
    Cplx left = parse_unary_c(cp);
    for (;;) {
        skip_ws_c(cp);
        if (cp->err) return (Cplx){0.0, 0.0};
        char op = *cp->p;
        if (op == '*') {
            cp->p++;
            left = c_mul(left, parse_unary_c(cp));
        } else if (op == '/') {
            cp->p++;
            left = c_div(left, parse_unary_c(cp), &cp->err);
        } else if (can_start_implicit_mul_c(cp->p)) {
            left = c_mul(left, parse_unary_c(cp));
        } else {
            break;
        }
    }
    return left;
}

static Cplx parse_expr_c(CplxParser *cp) {
    Cplx left = parse_term_c(cp);
    for (;;) {
        skip_ws_c(cp);
        if (cp->err) return (Cplx){0.0, 0.0};
        char op = *cp->p;
        if (op != '+' && op != '-') {
            break;
        }
        cp->p++;
        Cplx right = parse_term_c(cp);
        left = (op == '+') ? c_add(left, right) : c_sub(left, right);
    }
    return left;
}

static int eval_complex_expr(const char *expr, Cplx *out) {
    CplxParser cp = { expr, 0, 0 };
    Cplx v = parse_expr_c(&cp);
    skip_ws_c(&cp);
    if (cp.err || *cp.p != '\0' || !isfinite(v.re) || !isfinite(v.im)) {
        return 0;
    }
    *out = v;
    return 1;
}

static void format_complex(Cplx v, char *buf, size_t cap) {
    double re = (fabs(v.re) < 1e-11) ? 0.0 : v.re;
    double im = (fabs(v.im) < 1e-11) ? 0.0 : v.im;
    char rs[32], is[32];
    if (im == 0.0) {
        nspire_format_num(re, buf, cap);
        return;
    }
    if (re == 0.0) {
        if (fabs(im - 1.0) < 1e-9) { snprintf(buf, cap, "i"); return; }
        if (fabs(im + 1.0) < 1e-9) { snprintf(buf, cap, "-i"); return; }
        nspire_format_num(im, is, sizeof(is));
        snprintf(buf, cap, "%s*i", is);
        return;
    }
    nspire_format_num(re, rs, sizeof(rs));
    nspire_format_num(fabs(im), is, sizeof(is));
    if (fabs(fabs(im) - 1.0) < 1e-9) {
        snprintf(buf, cap, "%s %c i", rs, (im >= 0.0) ? '+' : '-');
    } else {
        snprintf(buf, cap, "%s %c %s*i", rs, (im >= 0.0) ? '+' : '-', is);
    }
}

/* =========================================================================
 * Fixed-Pool Symbolic AST for diff() & integrate()
 * ========================================================================= */

typedef enum {
    SYM_NUM = 0,
    SYM_VAR = 1,
    SYM_ADD = 2,
    SYM_SUB = 3,
    SYM_MUL = 4,
    SYM_DIV = 5,
    SYM_POW = 6,
    SYM_NEG = 7,
    SYM_SIN = 8,
    SYM_COS = 9,
    SYM_TAN = 10,
    SYM_EXP = 11,
    SYM_LN  = 12,
    SYM_SQRT= 13,
    SYM_ABS = 14,
    SYM_ATAN= 15
} SymKind;

typedef struct {
    SymKind kind;
    double  num;
    char    var[16];
    int     left;
    int     right;
} SymNode;

#define SYM_POOL_MAX 768

typedef struct {
    SymNode nodes[SYM_POOL_MAX];
    int     count;
    int     err;
} SymPool;

static SymPool g_sym_pool;

static int sym_alloc(SymPool *sp, SymKind kind, int left, int right, double num, const char *var) {
    if (sp->err || sp->count >= SYM_POOL_MAX) {
        sp->err = 1;
        return -1;
    }
    int idx = sp->count++;
    SymNode *n = &sp->nodes[idx];
    n->kind = kind;
    n->num = num;
    n->left = left;
    n->right = right;
    n->var[0] = '\0';
    if (var) {
        snprintf(n->var, sizeof(n->var), "%s", var);
    }
    return idx;
}

static int sym_num(SymPool *sp, double v) { return sym_alloc(sp, SYM_NUM, -1, -1, v, NULL); }
static int sym_var(SymPool *sp, const char *v) { return sym_alloc(sp, SYM_VAR, -1, -1, 0.0, v); }

static int sym_is_zero(const SymPool *sp, int id) {
    return id >= 0 && sp->nodes[id].kind == SYM_NUM && fabs(sp->nodes[id].num) < 1e-11;
}
static int sym_is_one(const SymPool *sp, int id) {
    return id >= 0 && sp->nodes[id].kind == SYM_NUM && fabs(sp->nodes[id].num - 1.0) < 1e-11;
}

static int sym_neg(SymPool *sp, int a);
static int sym_add(SymPool *sp, int a, int b);
static int sym_sub(SymPool *sp, int a, int b);
static int sym_mul(SymPool *sp, int a, int b);
static int sym_div(SymPool *sp, int a, int b);
static int sym_pow(SymPool *sp, int a, int b);

static int sym_neg(SymPool *sp, int a) {
    if (a < 0) return -1;
    if (sym_is_zero(sp, a)) return sym_num(sp, 0.0);
    if (sp->nodes[a].kind == SYM_NUM) return sym_num(sp, -sp->nodes[a].num);
    if (sp->nodes[a].kind == SYM_NEG) return sp->nodes[a].left;
    return sym_alloc(sp, SYM_NEG, a, -1, 0.0, NULL);
}

static int sym_add(SymPool *sp, int a, int b) {
    if (a < 0 || b < 0) return -1;
    if (sym_is_zero(sp, a)) return b;
    if (sym_is_zero(sp, b)) return a;
    if (sp->nodes[a].kind == SYM_NUM && sp->nodes[b].kind == SYM_NUM) {
        return sym_num(sp, sp->nodes[a].num + sp->nodes[b].num);
    }
    return sym_alloc(sp, SYM_ADD, a, b, 0.0, NULL);
}

static int sym_sub(SymPool *sp, int a, int b) {
    if (a < 0 || b < 0) return -1;
    if (sym_is_zero(sp, b)) return a;
    if (sym_is_zero(sp, a)) return sym_neg(sp, b);
    if (sp->nodes[b].kind == SYM_NEG) return sym_add(sp, a, sp->nodes[b].left);
    if (sp->nodes[a].kind == SYM_NUM && sp->nodes[b].kind == SYM_NUM) {
        return sym_num(sp, sp->nodes[a].num - sp->nodes[b].num);
    }
    return sym_alloc(sp, SYM_SUB, a, b, 0.0, NULL);
}

static int sym_mul(SymPool *sp, int a, int b) {
    if (a < 0 || b < 0) return -1;
    if (sym_is_zero(sp, a) || sym_is_zero(sp, b)) return sym_num(sp, 0.0);
    if (sym_is_one(sp, a)) return b;
    if (sym_is_one(sp, b)) return a;
    if (sp->nodes[a].kind == SYM_NEG && sp->nodes[b].kind == SYM_NEG) {
        return sym_mul(sp, sp->nodes[a].left, sp->nodes[b].left);
    }
    if (sp->nodes[a].kind == SYM_NEG) {
        return sym_neg(sp, sym_mul(sp, sp->nodes[a].left, b));
    }
    if (sp->nodes[b].kind == SYM_NEG) {
        return sym_neg(sp, sym_mul(sp, a, sp->nodes[b].left));
    }
    if (sp->nodes[a].kind == SYM_NUM && sp->nodes[b].kind == SYM_NUM) {
        return sym_num(sp, sp->nodes[a].num * sp->nodes[b].num);
    }
    /* Keep numeric scalars on the left and combine nested numeric factors: (2 * x) * c */
    if (sp->nodes[b].kind == SYM_NUM && sp->nodes[a].kind != SYM_NUM) {
        return sym_mul(sp, b, a);
    }
    if (sp->nodes[a].kind == SYM_NUM && sp->nodes[b].kind == SYM_MUL &&
        sp->nodes[sp->nodes[b].left].kind == SYM_NUM) {
        double c = sp->nodes[a].num * sp->nodes[sp->nodes[b].left].num;
        return sym_mul(sp, sym_num(sp, c), sp->nodes[b].right);
    }
    if (sp->nodes[a].kind == SYM_MUL && sp->nodes[sp->nodes[a].left].kind == SYM_NUM) {
        return sym_mul(sp, sp->nodes[a].left, sym_mul(sp, sp->nodes[a].right, b));
    }
    if (sp->nodes[b].kind == SYM_MUL && sp->nodes[sp->nodes[b].left].kind == SYM_NUM) {
        return sym_mul(sp, sp->nodes[b].left, sym_mul(sp, a, sp->nodes[b].right));
    }
    return sym_alloc(sp, SYM_MUL, a, b, 0.0, NULL);
}

static int sym_div(SymPool *sp, int a, int b) {
    if (a < 0 || b < 0) return -1;
    if (sym_is_zero(sp, a)) return sym_num(sp, 0.0);
    if (sym_is_one(sp, b)) return a;
    if (sp->nodes[a].kind == SYM_NUM && sp->nodes[b].kind == SYM_NUM &&
        fabs(sp->nodes[b].num) > 1e-12) {
        double q = sp->nodes[a].num / sp->nodes[b].num;
        if (fabs(q - round(q)) < 1e-10) {
            return sym_num(sp, round(q));
        }
    }
    return sym_alloc(sp, SYM_DIV, a, b, 0.0, NULL);
}

static int sym_pow(SymPool *sp, int a, int b) {
    if (a < 0 || b < 0) return -1;
    if (sym_is_zero(sp, b)) return sym_num(sp, 1.0);
    if (sym_is_one(sp, b)) return a;
    if (sym_is_zero(sp, a)) return sym_num(sp, 0.0);
    if (sp->nodes[a].kind == SYM_NUM && sp->nodes[b].kind == SYM_NUM) {
        return sym_num(sp, pow(sp->nodes[a].num, sp->nodes[b].num));
    }
    return sym_alloc(sp, SYM_POW, a, b, 0.0, NULL);
}

typedef struct {
    const char *p;
    SymPool    *sp;
    int         depth;
} SymParser;

static int sym_parse_expr(SymParser *pr);
static int sym_parse_unary(SymParser *pr);

static void sym_skip_ws(SymParser *pr) {
    while (*pr->p == ' ' || *pr->p == '\t' || *pr->p == '\n' || *pr->p == '\r') {
        pr->p++;
    }
}

static int sym_can_implicit_mul(const char *p) {
    while (*p == ' ' || *p == '\t') p++;
    return (*p == '(' || isdigit((unsigned char)*p) || *p == '.' || isalpha((unsigned char)*p));
}

static int sym_parse_primary(SymParser *pr) {
    sym_skip_ws(pr);
    if (pr->sp->err) return -1;

    if (*pr->p == '(') {
        if (++pr->depth > 40) { pr->sp->err = 1; return -1; }
        pr->p++;
        int id = sym_parse_expr(pr);
        sym_skip_ws(pr);
        if (*pr->p != ')') { pr->sp->err = 1; return -1; }
        pr->p++;
        pr->depth--;
        return id;
    }
    if (isdigit((unsigned char)*pr->p) || *pr->p == '.') {
        char *endptr = NULL;
        double v = strtod(pr->p, &endptr);
        if (endptr == pr->p) { pr->sp->err = 1; return -1; }
        pr->p = endptr;
        return sym_num(pr->sp, v);
    }
    if (isalpha((unsigned char)*pr->p) || *pr->p == '_') {
        const char *st = pr->p;
        while (isalnum((unsigned char)*pr->p) || *pr->p == '_') pr->p++;
        size_t len = (size_t)(pr->p - st);
        char name[16];
        size_t cpy = (len < sizeof(name) - 1) ? len : (sizeof(name) - 1);
        memcpy(name, st, cpy);
        name[cpy] = '\0';

        sym_skip_ws(pr);
        if (*pr->p == '(') {
            if (++pr->depth > 40) { pr->sp->err = 1; return -1; }
            pr->p++;
            int arg = sym_parse_expr(pr);
            sym_skip_ws(pr);
            if (*pr->p != ')') { pr->sp->err = 1; return -1; }
            pr->p++;
            pr->depth--;
            if (ident_eq_ci(name, cpy, "sin"))  return sym_alloc(pr->sp, SYM_SIN, arg, -1, 0.0, NULL);
            if (ident_eq_ci(name, cpy, "cos"))  return sym_alloc(pr->sp, SYM_COS, arg, -1, 0.0, NULL);
            if (ident_eq_ci(name, cpy, "tan"))  return sym_alloc(pr->sp, SYM_TAN, arg, -1, 0.0, NULL);
            if (ident_eq_ci(name, cpy, "exp"))  return sym_alloc(pr->sp, SYM_EXP, arg, -1, 0.0, NULL);
            if (ident_eq_ci(name, cpy, "ln"))   return sym_alloc(pr->sp, SYM_LN,  arg, -1, 0.0, NULL);
            if (ident_eq_ci(name, cpy, "sqrt")) return sym_alloc(pr->sp, SYM_SQRT,arg, -1, 0.0, NULL);
            if (ident_eq_ci(name, cpy, "abs"))  return sym_alloc(pr->sp, SYM_ABS, arg, -1, 0.0, NULL);
            if (ident_eq_ci(name, cpy, "atan")) return sym_alloc(pr->sp, SYM_ATAN,arg, -1, 0.0, NULL);
            pr->sp->err = 1;
            return -1;
        }
        return sym_var(pr->sp, name);
    }
    pr->sp->err = 1;
    return -1;
}

static int sym_parse_power(SymParser *pr) {
    int base = sym_parse_primary(pr);
    sym_skip_ws(pr);
    if (!pr->sp->err && *pr->p == '^') {
        pr->p++;
        int ex = sym_parse_unary(pr);
        return sym_pow(pr->sp, base, ex);
    }
    return base;
}

static int sym_parse_unary(SymParser *pr) {
    sym_skip_ws(pr);
    if (pr->sp->err) return -1;
    if (*pr->p == '+') { pr->p++; return sym_parse_unary(pr); }
    if (*pr->p == '-') { pr->p++; return sym_neg(pr->sp, sym_parse_unary(pr)); }
    return sym_parse_power(pr);
}

static int sym_parse_term(SymParser *pr) {
    int left = sym_parse_unary(pr);
    for (;;) {
        sym_skip_ws(pr);
        if (pr->sp->err) return -1;
        char op = *pr->p;
        if (op == '*') {
            pr->p++;
            left = sym_mul(pr->sp, left, sym_parse_unary(pr));
        } else if (op == '/') {
            pr->p++;
            left = sym_div(pr->sp, left, sym_parse_unary(pr));
        } else if (sym_can_implicit_mul(pr->p)) {
            left = sym_mul(pr->sp, left, sym_parse_unary(pr));
        } else {
            break;
        }
    }
    return left;
}

static int sym_parse_expr(SymParser *pr) {
    int left = sym_parse_term(pr);
    for (;;) {
        sym_skip_ws(pr);
        if (pr->sp->err) return -1;
        char op = *pr->p;
        if (op != '+' && op != '-') break;
        pr->p++;
        int right = sym_parse_term(pr);
        left = (op == '+') ? sym_add(pr->sp, left, right) : sym_sub(pr->sp, left, right);
    }
    return left;
}

static int sym_has_var(const SymPool *sp, int id, const char *var) {
    if (id < 0) return 0;
    const SymNode *n = &sp->nodes[id];
    if (n->kind == SYM_VAR) return strcmp(n->var, var) == 0;
    return sym_has_var(sp, n->left, var) || sym_has_var(sp, n->right, var);
}

static int sym_diff(SymPool *sp, int id, const char *var) {
    if (id < 0 || sp->err) return -1;
    if (!sym_has_var(sp, id, var)) return sym_num(sp, 0.0);

    const SymNode n = sp->nodes[id];
    switch (n.kind) {
    case SYM_VAR:
        return sym_num(sp, (strcmp(n.var, var) == 0) ? 1.0 : 0.0);
    case SYM_NEG:
        return sym_neg(sp, sym_diff(sp, n.left, var));
    case SYM_ADD:
        return sym_add(sp, sym_diff(sp, n.left, var), sym_diff(sp, n.right, var));
    case SYM_SUB:
        return sym_sub(sp, sym_diff(sp, n.left, var), sym_diff(sp, n.right, var));
    case SYM_MUL:
        return sym_add(sp,
                       sym_mul(sp, sym_diff(sp, n.left, var), n.right),
                       sym_mul(sp, n.left, sym_diff(sp, n.right, var)));
    case SYM_DIV: {
        int num = sym_sub(sp,
                          sym_mul(sp, sym_diff(sp, n.left, var), n.right),
                          sym_mul(sp, n.left, sym_diff(sp, n.right, var)));
        int den = sym_pow(sp, n.right, sym_num(sp, 2.0));
        return sym_div(sp, num, den);
    }
    case SYM_POW:
        if (!sym_has_var(sp, n.right, var)) {
            int du = sym_diff(sp, n.left, var);
            int p_minus_1 = sym_sub(sp, n.right, sym_num(sp, 1.0));
            return sym_mul(sp, sym_mul(sp, n.right, du), sym_pow(sp, n.left, p_minus_1));
        }
        if (!sym_has_var(sp, n.left, var)) {
            int dv = sym_diff(sp, n.right, var);
            if (sp->nodes[n.left].kind == SYM_VAR && strcmp(sp->nodes[n.left].var, "e") == 0) {
                return sym_mul(sp, dv, id);
            }
            int ln_a = sym_alloc(sp, SYM_LN, n.left, -1, 0.0, NULL);
            return sym_mul(sp, sym_mul(sp, dv, ln_a), id);
        }
        sp->err = 1;
        return -1;
    case SYM_SIN: {
        int du = sym_diff(sp, n.left, var);
        return sym_mul(sp, du, sym_alloc(sp, SYM_COS, n.left, -1, 0.0, NULL));
    }
    case SYM_COS: {
        int du = sym_diff(sp, n.left, var);
        return sym_neg(sp, sym_mul(sp, du, sym_alloc(sp, SYM_SIN, n.left, -1, 0.0, NULL)));
    }
    case SYM_TAN: {
        int du = sym_diff(sp, n.left, var);
        int c = sym_alloc(sp, SYM_COS, n.left, -1, 0.0, NULL);
        return sym_div(sp, du, sym_pow(sp, c, sym_num(sp, 2.0)));
    }
    case SYM_EXP:
        return sym_mul(sp, sym_diff(sp, n.left, var), id);
    case SYM_LN:
        return sym_div(sp, sym_diff(sp, n.left, var), n.left);
    case SYM_SQRT: {
        int du = sym_diff(sp, n.left, var);
        return sym_div(sp, du, sym_mul(sp, sym_num(sp, 2.0), id));
    }
    case SYM_ATAN: {
        int du = sym_diff(sp, n.left, var);
        int den = sym_add(sp, sym_num(sp, 1.0), sym_pow(sp, n.left, sym_num(sp, 2.0)));
        return sym_div(sp, du, den);
    }
    default:
        sp->err = 1;
        return -1;
    }
}

static int sym_prec(SymKind k) {
    switch (k) {
    case SYM_ADD:
    case SYM_SUB: return 1;
    case SYM_MUL:
    case SYM_DIV: return 2;
    case SYM_NEG: return 3;
    case SYM_POW: return 4;
    default:      return 5;
    }
}

static void sym_append(char *buf, size_t cap, size_t *pos, const char *s) {
    size_t len = strlen(s);
    if (*pos + len >= cap) {
        if (cap > *pos + 1) {
            memcpy(buf + *pos, s, cap - *pos - 1);
            *pos = cap - 1;
        }
        buf[*pos] = '\0';
        return;
    }
    memcpy(buf + *pos, s, len);
    *pos += len;
    buf[*pos] = '\0';
}

static void sym_format(const SymPool *sp, int id, int parent_prec, char *buf, size_t cap, size_t *pos) {
    if (id < 0 || *pos + 1 >= cap) return;
    const SymNode *n = &sp->nodes[id];
    int p = sym_prec(n->kind);
    int need_parens = (p < parent_prec);

    if (need_parens) sym_append(buf, cap, pos, "(");

    char num_s[32];
    switch (n->kind) {
    case SYM_NUM:
        if (n->num < 0.0 && parent_prec > 1) {
            nspire_format_num(n->num, num_s, sizeof(num_s));
            sym_append(buf, cap, pos, "(");
            sym_append(buf, cap, pos, num_s);
            sym_append(buf, cap, pos, ")");
        } else {
            nspire_format_num(n->num, num_s, sizeof(num_s));
            sym_append(buf, cap, pos, num_s);
        }
        break;
    case SYM_VAR:
        sym_append(buf, cap, pos, n->var);
        break;
    case SYM_NEG: {
        sym_append(buf, cap, pos, "-");
        SymKind lk = sp->nodes[n->left].kind;
        int sub_prec = (lk == SYM_MUL || lk == SYM_DIV || lk == SYM_POW) ? 2 : 3;
        sym_format(sp, n->left, sub_prec, buf, cap, pos);
        break;
    }
    case SYM_ADD:
        sym_format(sp, n->left, 1, buf, cap, pos);
        if (sp->nodes[n->right].kind == SYM_NEG) {
            sym_append(buf, cap, pos, " - ");
            sym_format(sp, sp->nodes[n->right].left, 2, buf, cap, pos);
        } else if (sp->nodes[n->right].kind == SYM_NUM && sp->nodes[n->right].num < 0.0) {
            nspire_format_num(-sp->nodes[n->right].num, num_s, sizeof(num_s));
            sym_append(buf, cap, pos, " - ");
            sym_append(buf, cap, pos, num_s);
        } else if (sp->nodes[n->right].kind == SYM_MUL &&
                   sp->nodes[sp->nodes[n->right].left].kind == SYM_NUM &&
                   sp->nodes[sp->nodes[n->right].left].num < 0.0) {
            sym_append(buf, cap, pos, " - ");
            double abs_l = -sp->nodes[sp->nodes[n->right].left].num;
            if (fabs(abs_l - 1.0) < 1e-11) {
                sym_format(sp, sp->nodes[n->right].right, 2, buf, cap, pos);
            } else {
                nspire_format_num(abs_l, num_s, sizeof(num_s));
                sym_append(buf, cap, pos, num_s);
                sym_append(buf, cap, pos, "*");
                sym_format(sp, sp->nodes[n->right].right, 2, buf, cap, pos);
            }
        } else {
            sym_append(buf, cap, pos, " + ");
            sym_format(sp, n->right, 1, buf, cap, pos);
        }
        break;
    case SYM_SUB:
        sym_format(sp, n->left, 1, buf, cap, pos);
        sym_append(buf, cap, pos, " - ");
        sym_format(sp, n->right, 2, buf, cap, pos);
        break;
    case SYM_MUL:
        if (sp->nodes[n->left].kind == SYM_NUM && fabs(sp->nodes[n->left].num + 1.0) < 1e-11) {
            sym_append(buf, cap, pos, "-");
            SymKind rk = sp->nodes[n->right].kind;
            int sub_prec = (rk == SYM_MUL || rk == SYM_DIV || rk == SYM_POW) ? 2 : 3;
            sym_format(sp, n->right, sub_prec, buf, cap, pos);
        } else {
            sym_format(sp, n->left, 2, buf, cap, pos);
            sym_append(buf, cap, pos, "*");
            sym_format(sp, n->right, 2, buf, cap, pos);
        }
        break;
    case SYM_DIV:
        sym_format(sp, n->left, 2, buf, cap, pos);
        sym_append(buf, cap, pos, "/");
        sym_format(sp, n->right, 3, buf, cap, pos);
        break;
    case SYM_POW:
        sym_format(sp, n->left, 5, buf, cap, pos);
        sym_append(buf, cap, pos, "^");
        sym_format(sp, n->right, 4, buf, cap, pos);
        break;
    case SYM_SIN: case SYM_COS: case SYM_TAN:
    case SYM_EXP: case SYM_LN: case SYM_SQRT: case SYM_ABS: case SYM_ATAN: {
        const char *fn = "f";
        if (n->kind == SYM_SIN) fn = "sin";
        else if (n->kind == SYM_COS) fn = "cos";
        else if (n->kind == SYM_TAN) fn = "tan";
        else if (n->kind == SYM_EXP) fn = "exp";
        else if (n->kind == SYM_LN) fn = "ln";
        else if (n->kind == SYM_SQRT) fn = "sqrt";
        else if (n->kind == SYM_ABS) fn = "abs";
        else if (n->kind == SYM_ATAN) fn = "atan";
        sym_append(buf, cap, pos, fn);
        sym_append(buf, cap, pos, "(");
        sym_format(sp, n->left, 0, buf, cap, pos);
        sym_append(buf, cap, pos, ")");
        break;
    }
    default:
        break;
    }

    if (need_parens) sym_append(buf, cap, pos, ")");
}

/* =========================================================================
 * Algebraic Simplifier (negation distribution + like-term cancellation)
 * ========================================================================= */

static int sym_equal(const SymPool *sp, int a, int b) {
    if (a < 0 || b < 0) return (a == b);
    if (a == b) return 1;
    const SymNode *na = &sp->nodes[a];
    const SymNode *nb = &sp->nodes[b];
    if (na->kind != nb->kind) return 0;
    switch (na->kind) {
    case SYM_NUM:
        return fabs(na->num - nb->num) < 1e-10;
    case SYM_VAR:
        return strcmp(na->var, nb->var) == 0;
    case SYM_NEG:
    case SYM_SIN: case SYM_COS: case SYM_TAN:
    case SYM_EXP: case SYM_LN:  case SYM_SQRT:
    case SYM_ABS: case SYM_ATAN:
        return sym_equal(sp, na->left, nb->left);
    case SYM_SUB:
    case SYM_DIV:
    case SYM_POW:
        return sym_equal(sp, na->left, nb->left) && sym_equal(sp, na->right, nb->right);
    case SYM_ADD:
    case SYM_MUL:
        return (sym_equal(sp, na->left, nb->left) && sym_equal(sp, na->right, nb->right)) ||
               (sym_equal(sp, na->left, nb->right) && sym_equal(sp, na->right, nb->left));
    default:
        return 0;
    }
}

static int sym_distribute_neg(SymPool *sp, int id) {
    if (id < 0 || sp->err) return -1;
    const SymNode n = sp->nodes[id];
    if (n.kind == SYM_ADD) {
        return sym_add(sp, sym_distribute_neg(sp, n.left), sym_distribute_neg(sp, n.right));
    }
    if (n.kind == SYM_SUB) {
        return sym_add(sp, sym_distribute_neg(sp, n.left), n.right);
    }
    return sym_neg(sp, id);
}

static void sym_split_coeff(const SymPool *sp, int id, double *out_coeff, int *out_base) {
    if (id < 0) {
        *out_coeff = 0.0;
        *out_base = -1;
        return;
    }
    const SymNode *n = &sp->nodes[id];
    if (n->kind == SYM_NUM) {
        *out_coeff = n->num;
        *out_base = -1;
        return;
    }
    if (n->kind == SYM_NEG) {
        sym_split_coeff(sp, n->left, out_coeff, out_base);
        *out_coeff = -(*out_coeff);
        return;
    }
    if (n->kind == SYM_MUL && n->left >= 0 && sp->nodes[n->left].kind == SYM_NUM) {
        sym_split_coeff(sp, n->right, out_coeff, out_base);
        *out_coeff *= sp->nodes[n->left].num;
        return;
    }
    *out_coeff = 1.0;
    *out_base = id;
}

static int sym_simplify(SymPool *sp, int id);

#define SYM_MAX_SUMMANDS 32

static void sym_collect_summands(SymPool *sp, int id, double sign,
                                 double *coeffs, int *bases, int *n_terms) {
    if (id < 0 || sp->err) return;
    const SymNode n = sp->nodes[id];
    if (n.kind == SYM_ADD) {
        sym_collect_summands(sp, n.left, sign, coeffs, bases, n_terms);
        sym_collect_summands(sp, n.right, sign, coeffs, bases, n_terms);
        return;
    }
    if (n.kind == SYM_SUB) {
        sym_collect_summands(sp, n.left, sign, coeffs, bases, n_terms);
        sym_collect_summands(sp, n.right, -sign, coeffs, bases, n_terms);
        return;
    }
    if (n.kind == SYM_NEG) {
        sym_collect_summands(sp, n.left, -sign, coeffs, bases, n_terms);
        return;
    }
    double c = 1.0;
    int base = id;
    sym_split_coeff(sp, id, &c, &base);
    c *= sign;
    if (fabs(c) < 1e-12) return;

    for (int i = 0; i < *n_terms; i++) {
        if ((bases[i] == -1 && base == -1) ||
            (bases[i] >= 0 && base >= 0 && sym_equal(sp, bases[i], base))) {
            coeffs[i] += c;
            return;
        }
    }
    if (*n_terms < SYM_MAX_SUMMANDS) {
        coeffs[*n_terms] = c;
        bases[*n_terms] = base;
        (*n_terms)++;
    }
}

static int sym_rebuild_from_summands(SymPool *sp, const double *coeffs, const int *bases, int n_terms) {
    int acc = -1;
    for (int i = 0; i < n_terms; i++) {
        double c = coeffs[i];
        if (fabs(c) < 1e-11) continue;
        int term = -1;
        if (bases[i] == -1) {
            term = sym_num(sp, c);
        } else if (fabs(c - 1.0) < 1e-11) {
            term = bases[i];
        } else if (fabs(c + 1.0) < 1e-11) {
            term = sym_neg(sp, bases[i]);
        } else {
            term = sym_mul(sp, sym_num(sp, c), bases[i]);
        }
        if (acc < 0) {
            acc = term;
        } else if (c < 0.0 && bases[i] >= 0) {
            double ac = -c;
            int pos_term = (fabs(ac - 1.0) < 1e-11) ? bases[i] : sym_mul(sp, sym_num(sp, ac), bases[i]);
            acc = sym_sub(sp, acc, pos_term);
        } else if (c < 0.0 && bases[i] == -1) {
            acc = sym_sub(sp, acc, sym_num(sp, -c));
        } else {
            acc = sym_add(sp, acc, term);
        }
    }
    return (acc < 0) ? sym_num(sp, 0.0) : acc;
}

static int sym_simplify(SymPool *sp, int id) {
    if (id < 0 || sp->err) return -1;
    const SymNode n = sp->nodes[id];
    switch (n.kind) {
    case SYM_NUM:
    case SYM_VAR:
        return id;
    case SYM_NEG: {
        int sub = sym_simplify(sp, n.left);
        if (sub < 0 || sp->err) return -1;
        SymKind sk = sp->nodes[sub].kind;
        if (sk == SYM_ADD || sk == SYM_SUB) {
            int dist = sym_distribute_neg(sp, sub);
            return sym_simplify(sp, dist);
        }
        return sym_neg(sp, sub);
    }
    case SYM_ADD:
    case SYM_SUB: {
        int l = sym_simplify(sp, n.left);
        int r = sym_simplify(sp, n.right);
        if (l < 0 || r < 0 || sp->err) return -1;
        int combined = (n.kind == SYM_ADD) ? sym_add(sp, l, r) : sym_sub(sp, l, r);
        if (combined < 0 || sp->err) return -1;
        if (sp->nodes[combined].kind != SYM_ADD &&
            sp->nodes[combined].kind != SYM_SUB &&
            sp->nodes[combined].kind != SYM_NEG) {
            return combined;
        }
        double coeffs[SYM_MAX_SUMMANDS];
        int bases[SYM_MAX_SUMMANDS];
        int n_terms = 0;
        sym_collect_summands(sp, combined, 1.0, coeffs, bases, &n_terms);
        return sym_rebuild_from_summands(sp, coeffs, bases, n_terms);
    }
    case SYM_MUL: {
        int l = sym_simplify(sp, n.left);
        int r = sym_simplify(sp, n.right);
        return sym_mul(sp, l, r);
    }
    case SYM_DIV: {
        int l = sym_simplify(sp, n.left);
        int r = sym_simplify(sp, n.right);
        return sym_div(sp, l, r);
    }
    case SYM_POW: {
        int l = sym_simplify(sp, n.left);
        int r = sym_simplify(sp, n.right);
        return sym_pow(sp, l, r);
    }
    case SYM_SIN: case SYM_COS: case SYM_TAN:
    case SYM_EXP: case SYM_LN:  case SYM_SQRT:
    case SYM_ABS: case SYM_ATAN: {
        int sub = sym_simplify(sp, n.left);
        if (sub < 0 || sp->err) return -1;
        if (sub == n.left) return id;
        return sym_alloc(sp, n.kind, sub, -1, 0.0, NULL);
    }
    default:
        return id;
    }
}

/* Match linear inner `a*var + b` inside trig/exp for elementary symbolic integration. */
static int sym_match_linear(const SymPool *sp, int id, const char *var, double *a, double *b) {
    if (id < 0) return 0;
    const SymNode *n = &sp->nodes[id];
    if (!sym_has_var(sp, id, var)) {
        if (n->kind == SYM_NUM) { *a = 0.0; *b = n->num; return 1; }
        return 0;
    }
    if (n->kind == SYM_VAR && strcmp(n->var, var) == 0) {
        *a = 1.0; *b = 0.0; return 1;
    }
    if (n->kind == SYM_NEG) {
        double a0, b0;
        if (!sym_match_linear(sp, n->left, var, &a0, &b0)) return 0;
        *a = -a0; *b = -b0; return 1;
    }
    if (n->kind == SYM_ADD || n->kind == SYM_SUB) {
        double a0, b0, a1, b1;
        if (!sym_match_linear(sp, n->left, var, &a0, &b0) ||
            !sym_match_linear(sp, n->right, var, &a1, &b1)) return 0;
        *a = (n->kind == SYM_ADD) ? (a0 + a1) : (a0 - a1);
        *b = (n->kind == SYM_ADD) ? (b0 + b1) : (b0 - b1);
        return 1;
    }
    if (n->kind == SYM_MUL) {
        if (sp->nodes[n->left].kind == SYM_NUM) {
            double a0, b0;
            if (!sym_match_linear(sp, n->right, var, &a0, &b0)) return 0;
            *a = sp->nodes[n->left].num * a0;
            *b = sp->nodes[n->left].num * b0;
            return 1;
        }
        if (sp->nodes[n->right].kind == SYM_NUM) {
            double a0, b0;
            if (!sym_match_linear(sp, n->left, var, &a0, &b0)) return 0;
            *a = sp->nodes[n->right].num * a0;
            *b = sp->nodes[n->right].num * b0;
            return 1;
        }
    }
    return 0;
}

/* Recursively evaluate a symbolic AST at `var = x_val`. */
static double sym_eval_ast(const SymPool *sp, int id, const char *var, double x_val, int *err) {
    if (id < 0 || *err) { *err = 1; return 0.0; }
    const SymNode *n = &sp->nodes[id];
    double l = 0.0, r = 0.0;
    switch (n->kind) {
    case SYM_NUM: return n->num;
    case SYM_VAR:
        if (strcmp(n->var, var) == 0) return x_val;
        if (ident_eq_ci(n->var, strlen(n->var), "pi")) return M_PI;
        if (ident_eq_ci(n->var, strlen(n->var), "e"))  return M_E;
        *err = 1;
        return 0.0;
    case SYM_NEG: return -sym_eval_ast(sp, n->left, var, x_val, err);
    case SYM_ADD:
        l = sym_eval_ast(sp, n->left, var, x_val, err);
        r = sym_eval_ast(sp, n->right, var, x_val, err);
        return l + r;
    case SYM_SUB:
        l = sym_eval_ast(sp, n->left, var, x_val, err);
        r = sym_eval_ast(sp, n->right, var, x_val, err);
        return l - r;
    case SYM_MUL:
        l = sym_eval_ast(sp, n->left, var, x_val, err);
        r = sym_eval_ast(sp, n->right, var, x_val, err);
        return l * r;
    case SYM_DIV:
        l = sym_eval_ast(sp, n->left, var, x_val, err);
        r = sym_eval_ast(sp, n->right, var, x_val, err);
        if (fabs(r) < 1e-14) { *err = 2; return 0.0; }
        return l / r;
    case SYM_POW:
        l = sym_eval_ast(sp, n->left, var, x_val, err);
        r = sym_eval_ast(sp, n->right, var, x_val, err);
        l = pow(l, r);
        if (!isfinite(l)) *err = 3;
        return l;
    case SYM_SIN:  return sin(sym_eval_ast(sp, n->left, var, x_val, err));
    case SYM_COS:  return cos(sym_eval_ast(sp, n->left, var, x_val, err));
    case SYM_TAN:  l = tan(sym_eval_ast(sp, n->left, var, x_val, err)); if (!isfinite(l)) *err = 3; return l;
    case SYM_EXP:  l = exp(sym_eval_ast(sp, n->left, var, x_val, err)); if (!isfinite(l)) *err = 3; return l;
    case SYM_LN:
        l = sym_eval_ast(sp, n->left, var, x_val, err);
        if (l <= 0.0) { *err = 3; return 0.0; }
        return log(l);
    case SYM_SQRT:
        l = sym_eval_ast(sp, n->left, var, x_val, err);
        if (l < 0.0) { *err = 3; return 0.0; }
        return sqrt(l);
    case SYM_ABS:  return fabs(sym_eval_ast(sp, n->left, var, x_val, err));
    case SYM_ATAN: return atan(sym_eval_ast(sp, n->left, var, x_val, err));
    default: *err = 1; return 0.0;
    }
}

/* Match quadratic expression `a*var^2 + b*var + c`. */
static int sym_match_quad_terms(const SymPool *sp, int id, const char *var,
                                double *a, double *b, double *c) {
    if (id < 0) return 0;
    const SymNode *n = &sp->nodes[id];
    if (!sym_has_var(sp, id, var)) {
        if (n->kind == SYM_NUM) { *a = 0.0; *b = 0.0; *c = n->num; return 1; }
        return 0;
    }
    if (n->kind == SYM_VAR && strcmp(n->var, var) == 0) {
        *a = 0.0; *b = 1.0; *c = 0.0; return 1;
    }
    if (n->kind == SYM_NEG) {
        double a0, b0, c0;
        if (!sym_match_quad_terms(sp, n->left, var, &a0, &b0, &c0)) return 0;
        *a = -a0; *b = -b0; *c = -c0; return 1;
    }
    if (n->kind == SYM_ADD || n->kind == SYM_SUB) {
        double a0, b0, c0, a1, b1, c1;
        if (!sym_match_quad_terms(sp, n->left, var, &a0, &b0, &c0) ||
            !sym_match_quad_terms(sp, n->right, var, &a1, &b1, &c1)) return 0;
        double s = (n->kind == SYM_ADD) ? 1.0 : -1.0;
        *a = a0 + s * a1;
        *b = b0 + s * b1;
        *c = c0 + s * c1;
        return 1;
    }
    if (n->kind == SYM_POW && sp->nodes[n->left].kind == SYM_VAR &&
        strcmp(sp->nodes[n->left].var, var) == 0 &&
        sp->nodes[n->right].kind == SYM_NUM && fabs(sp->nodes[n->right].num - 2.0) < 1e-11) {
        *a = 1.0; *b = 0.0; *c = 0.0; return 1;
    }
    if (n->kind == SYM_MUL) {
        if (sp->nodes[n->left].kind == SYM_NUM) {
            double a0, b0, c0;
            if (!sym_match_quad_terms(sp, n->right, var, &a0, &b0, &c0)) return 0;
            double k = sp->nodes[n->left].num;
            *a = k * a0; *b = k * b0; *c = k * c0; return 1;
        }
        if (sp->nodes[n->right].kind == SYM_NUM) {
            double a0, b0, c0;
            if (!sym_match_quad_terms(sp, n->left, var, &a0, &b0, &c0)) return 0;
            double k = sp->nodes[n->right].num;
            *a = k * a0; *b = k * b0; *c = k * c0; return 1;
        }
    }
    return 0;
}

static int sym_var_pow(SymPool *sp, const char *var, int n) {
    if (n == 0) return sym_num(sp, 1.0);
    if (n == 1) return sym_var(sp, var);
    return sym_pow(sp, sym_var(sp, var), sym_num(sp, (double)n));
}

/* Simplify `(scalar_expr) * (num_expr / den_val)` cleanly without spurious floats. */
static int sym_apply_scalar_over_den(SymPool *sp, int scalar_id, int has_num_scalar,
                                     double scalar_val, int num_id, double den_val) {
    if (den_val < 0.0) {
        num_id = sym_neg(sp, num_id);
        den_val = -den_val;
    }
    if (has_num_scalar) {
        double q = scalar_val / den_val;
        double q_round = round(q);
        if (fabs(q - q_round) < 1e-10) {
            return sym_mul(sp, sym_num(sp, q_round), num_id);
        }
        /* Cancel integer GCD if both scalar_val and den_val are integers. */
        double rs = round(fabs(scalar_val)), rd = round(den_val);
        if (fabs(fabs(scalar_val) - rs) < 1e-10 && fabs(den_val - rd) < 1e-10 &&
            rs < 1e6 && rd < 1e6 && rd > 0.0) {
            long ia = (long)rs, ib = (long)rd;
            while (ib != 0) { long t = ia % ib; ia = ib; ib = t; }
            if (ia > 1) {
                double ns = (scalar_val < 0.0 ? -1.0 : 1.0) * (double)((long)rs / ia);
                double nd = (double)((long)rd / ia);
                return sym_div(sp, sym_mul(sp, sym_num(sp, ns), num_id), sym_num(sp, nd));
            }
        }
        return sym_div(sp, sym_mul(sp, sym_num(sp, scalar_val), num_id), sym_num(sp, den_val));
    }
    return sym_div(sp, sym_mul(sp, scalar_id, num_id), sym_num(sp, den_val));
}

/* Recursive LIATE integration by parts for x^n * sin(a*x+b) and x^n * cos(a*x+b). */
static int sym_ibp_trig(SymPool *sp, const char *var, int n, int is_sin, int inner_id, double a) {
    int fn_trig = sym_alloc(sp, is_sin ? SYM_COS : SYM_SIN, inner_id, -1, 0.0, NULL);
    int xp = sym_var_pow(sp, var, n);
    int term1_num = sym_mul(sp, xp, fn_trig);
    int term1 = sym_div(sp, is_sin ? sym_neg(sp, term1_num) : term1_num, sym_num(sp, a));
    if (n == 0) {
        return term1;
    }
    int sub = sym_ibp_trig(sp, var, n - 1, !is_sin, inner_id, a);
    int term2 = sym_div(sp, sym_mul(sp, sym_num(sp, (double)n), sub), sym_num(sp, a));
    return is_sin ? sym_add(sp, term1, term2) : sym_sub(sp, term1, term2);
}

/* Tabular LIATE integration by parts for x^n * exp(a*x+b). */
static int sym_ibp_exp(SymPool *sp, const char *var, int n, int exp_id,
                       double a, double b, int has_num_scalar, double scalar_val, int scalar_id) {
    if (n == 1 && fabs(b) < 1e-11) {
        int ax_m1 = sym_sub(sp, sym_mul(sp, sym_num(sp, a), sym_var(sp, var)), sym_num(sp, 1.0));
        int num = sym_mul(sp, ax_m1, exp_id);
        return sym_apply_scalar_over_den(sp, scalar_id, has_num_scalar, scalar_val, num, a * a);
    }
    double a_pown1 = pow(a, (double)(n + 1));
    int poly_sum = -1;
    double fact_n = 1.0;
    for (int j = 2; j <= n; j++) fact_n *= (double)j;

    for (int k = 0; k <= n; k++) {
        double fact_nk = 1.0;
        for (int j = 2; j <= (n - k); j++) fact_nk *= (double)j;
        double coef = ((k & 1) ? -1.0 : 1.0) * (fact_n / fact_nk) * pow(a, (double)(n - k));
        int term = sym_mul(sp, sym_num(sp, coef), sym_var_pow(sp, var, n - k));
        poly_sum = (poly_sum < 0) ? term : sym_add(sp, poly_sum, term);
    }
    int num = sym_mul(sp, poly_sum, exp_id);
    return sym_apply_scalar_over_den(sp, scalar_id, has_num_scalar, scalar_val, num, a_pown1);
}

static void sym_flatten_mul(const SymPool *sp, int id, int *factors, int *n_factors, int max_f) {
    if (id < 0 || *n_factors >= max_f) return;
    if (sp->nodes[id].kind == SYM_MUL) {
        sym_flatten_mul(sp, sp->nodes[id].left, factors, n_factors, max_f);
        sym_flatten_mul(sp, sp->nodes[id].right, factors, n_factors, max_f);
    } else {
        factors[(*n_factors)++] = id;
    }
}

static int sym_integrate(SymPool *sp, int id, const char *var);

/* =========================================================================
 * Trig-Ratio, Secant/Cosecant & Trig-Power Integration Helpers
 * ========================================================================= */

static int sym_match_same_linear(double a1, double b1, double a2, double b2) {
    return fabs(a1 - a2) < 1e-10 && fabs(b1 - b2) < 1e-10;
}

static int sym_match_trig_pow(const SymPool *sp, int id, const char *var,
                              SymKind *out_kind, int *out_arg,
                              double *out_a, double *out_b, int *out_exp) {
    if (id < 0) return 0;
    const SymNode *n = &sp->nodes[id];
    if (n->kind == SYM_SIN || n->kind == SYM_COS || n->kind == SYM_TAN) {
        double a = 0.0, b = 0.0;
        if (sym_match_linear(sp, n->left, var, &a, &b) && fabs(a) > 1e-11) {
            if (out_kind) *out_kind = n->kind;
            if (out_arg)  *out_arg  = n->left;
            if (out_a)    *out_a    = a;
            if (out_b)    *out_b    = b;
            if (out_exp)  *out_exp  = 1;
            return 1;
        }
        return 0;
    }
    if (n->kind == SYM_POW && n->left >= 0 && n->right >= 0 &&
        sp->nodes[n->right].kind == SYM_NUM) {
        double p = sp->nodes[n->right].num;
        if (p >= 1.0 && p <= 6.0 && fabs(p - round(p)) < 1e-10) {
            const SymNode *base = &sp->nodes[n->left];
            if (base->kind == SYM_SIN || base->kind == SYM_COS || base->kind == SYM_TAN) {
                double a = 0.0, b = 0.0;
                if (sym_match_linear(sp, base->left, var, &a, &b) && fabs(a) > 1e-11) {
                    if (out_kind) *out_kind = base->kind;
                    if (out_arg)  *out_arg  = base->left;
                    if (out_a)    *out_a    = a;
                    if (out_b)    *out_b    = b;
                    if (out_exp)  *out_exp  = (int)round(p);
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int sym_split_const_factor(SymPool *sp, int id, const char *var,
                                  int *out_core, double *out_k, int *out_has_k,
                                  int *out_sym_k) {
    if (id < 0) return 0;
    int cur = id;
    double k = 1.0;
    int has_k = 1;
    int sym_k = -1;
    while (cur >= 0) {
        const SymNode *n = &sp->nodes[cur];
        if (n->kind == SYM_NEG) {
            k = -k;
            cur = n->left;
            continue;
        }
        if (n->kind == SYM_MUL) {
            if (!sym_has_var(sp, n->left, var)) {
                if (sp->nodes[n->left].kind == SYM_NUM && has_k) {
                    k *= sp->nodes[n->left].num;
                } else {
                    if (has_k && fabs(k - 1.0) >= 1e-11) {
                        sym_k = (sym_k < 0) ? sym_num(sp, k) : sym_mul(sp, sym_num(sp, k), sym_k);
                        k = 1.0;
                    }
                    has_k = 0;
                    sym_k = (sym_k < 0) ? n->left : sym_mul(sp, sym_k, n->left);
                }
                cur = n->right;
                continue;
            }
            if (!sym_has_var(sp, n->right, var)) {
                if (sp->nodes[n->right].kind == SYM_NUM && has_k) {
                    k *= sp->nodes[n->right].num;
                } else {
                    if (has_k && fabs(k - 1.0) >= 1e-11) {
                        sym_k = (sym_k < 0) ? sym_num(sp, k) : sym_mul(sp, sym_num(sp, k), sym_k);
                        k = 1.0;
                    }
                    has_k = 0;
                    sym_k = (sym_k < 0) ? n->right : sym_mul(sp, sym_k, n->right);
                }
                cur = n->left;
                continue;
            }
        }
        break;
    }
    *out_core = cur;
    *out_k = k;
    *out_has_k = has_k;
    *out_sym_k = sym_k;
    return 1;
}

static int sym_make_int_sec(SymPool *sp, int arg, double a) {
    int s = sym_alloc(sp, SYM_SIN, arg, -1, 0.0, NULL);
    int c = sym_alloc(sp, SYM_COS, arg, -1, 0.0, NULL);
    int ratio = sym_div(sp, sym_add(sp, sym_num(sp, 1.0), s), c);
    int ln_abs = sym_alloc(sp, SYM_LN,
                           sym_alloc(sp, SYM_ABS, ratio, -1, 0.0, NULL),
                           -1, 0.0, NULL);
    if (fabs(a - 1.0) < 1e-11) return ln_abs;
    return sym_div(sp, ln_abs, sym_num(sp, a));
}

static int sym_make_int_csc(SymPool *sp, int arg, double a) {
    int c = sym_alloc(sp, SYM_COS, arg, -1, 0.0, NULL);
    int s = sym_alloc(sp, SYM_SIN, arg, -1, 0.0, NULL);
    int ratio = sym_div(sp, sym_sub(sp, sym_num(sp, 1.0), c), s);
    int ln_abs = sym_alloc(sp, SYM_LN,
                           sym_alloc(sp, SYM_ABS, ratio, -1, 0.0, NULL),
                           -1, 0.0, NULL);
    if (fabs(a - 1.0) < 1e-11) return ln_abs;
    return sym_div(sp, ln_abs, sym_num(sp, a));
}

static int sym_try_integrate_trig_pair(SymPool *sp, const char *var,
                                       int f0, int f1,
                                       int scalar_id, int has_num_scalar,
                                       double scalar_val) {
    SymKind k0 = SYM_NUM, k1 = SYM_NUM;
    int arg0 = -1, arg1 = -1, e0 = 0, e1 = 0;
    double a0 = 0.0, b0 = 0.0, a1 = 0.0, b1 = 0.0;
    if (!sym_match_trig_pow(sp, f0, var, &k0, &arg0, &a0, &b0, &e0) ||
        !sym_match_trig_pow(sp, f1, var, &k1, &arg1, &a1, &b1, &e1)) {
        return -1;
    }
    if (!sym_match_same_linear(a0, b0, a1, b1)) {
        return -1;
    }
    if (k0 == SYM_SIN && k1 == SYM_COS && e1 == 1 && e0 >= 1) {
        int s = sym_alloc(sp, SYM_SIN, arg0, -1, 0.0, NULL);
        int spow = sym_pow(sp, s, sym_num(sp, (double)(e0 + 1)));
        return sym_apply_scalar_over_den(sp, scalar_id, has_num_scalar, scalar_val,
                                         spow, a0 * (double)(e0 + 1));
    }
    if (k1 == SYM_SIN && k0 == SYM_COS && e0 == 1 && e1 >= 1) {
        int s = sym_alloc(sp, SYM_SIN, arg1, -1, 0.0, NULL);
        int spow = sym_pow(sp, s, sym_num(sp, (double)(e1 + 1)));
        return sym_apply_scalar_over_den(sp, scalar_id, has_num_scalar, scalar_val,
                                         spow, a1 * (double)(e1 + 1));
    }
    if (k0 == SYM_COS && k1 == SYM_SIN && e1 == 1 && e0 >= 1) {
        int c = sym_alloc(sp, SYM_COS, arg0, -1, 0.0, NULL);
        int cpow = sym_pow(sp, c, sym_num(sp, (double)(e0 + 1)));
        if (has_num_scalar) {
            return sym_apply_scalar_over_den(sp, scalar_id, 1, -scalar_val,
                                             cpow, a0 * (double)(e0 + 1));
        }
        return sym_apply_scalar_over_den(sp, scalar_id, 0, 1.0,
                                         sym_neg(sp, cpow), a0 * (double)(e0 + 1));
    }
    if (k1 == SYM_COS && k0 == SYM_SIN && e0 == 1 && e1 >= 1) {
        int c = sym_alloc(sp, SYM_COS, arg1, -1, 0.0, NULL);
        int cpow = sym_pow(sp, c, sym_num(sp, (double)(e1 + 1)));
        if (has_num_scalar) {
            return sym_apply_scalar_over_den(sp, scalar_id, 1, -scalar_val,
                                             cpow, a1 * (double)(e1 + 1));
        }
        return sym_apply_scalar_over_den(sp, scalar_id, 0, 1.0,
                                         sym_neg(sp, cpow), a1 * (double)(e1 + 1));
    }
    return -1;
}

static int sym_integrate_mul(SymPool *sp, int id, const char *var) {
    int factors[16];
    int nf = 0;
    sym_flatten_mul(sp, id, factors, &nf, 16);

    /* Distribute simple `(A + B) * g` or `(A - B) * g` when one factor is a sum/diff. */
    if (nf == 2) {
        for (int sidx = 0; sidx < 2; sidx++) {
            int f_sum = factors[sidx];
            int f_oth = factors[1 - sidx];
            SymKind sk = sp->nodes[f_sum].kind;
            if ((sk == SYM_ADD || sk == SYM_SUB) && sym_has_var(sp, f_sum, var) && sym_has_var(sp, f_oth, var)) {
                int i1 = sym_integrate(sp, sym_mul(sp, sp->nodes[f_sum].left, f_oth), var);
                if (sp->err || i1 < 0) return -1;
                int i2 = sym_integrate(sp, sym_mul(sp, sp->nodes[f_sum].right, f_oth), var);
                if (sp->err || i2 < 0) return -1;
                return (sk == SYM_ADD) ? sym_add(sp, i1, i2) : sym_sub(sp, i1, i2);
            }
        }
    }

    int scalar_id = -1;
    int has_num_scalar = 1;
    double scalar_val = 1.0;
    int poly_pow = 0;
    int trans_id = -1;
    int trans_id2 = -1;

    for (int i = 0; i < nf; i++) {
        int fid = factors[i];
        if (!sym_has_var(sp, fid, var)) {
            if (sp->nodes[fid].kind == SYM_NUM && has_num_scalar) {
                scalar_val *= sp->nodes[fid].num;
            } else {
                if (has_num_scalar && fabs(scalar_val - 1.0) >= 1e-11) {
                    scalar_id = (scalar_id < 0) ? sym_num(sp, scalar_val) : sym_mul(sp, sym_num(sp, scalar_val), scalar_id);
                    scalar_val = 1.0;
                }
                has_num_scalar = 0;
                scalar_id = (scalar_id < 0) ? fid : sym_mul(sp, scalar_id, fid);
            }
            continue;
        }
        const SymNode *fn = &sp->nodes[fid];
        if (fn->kind == SYM_VAR && strcmp(fn->var, var) == 0) {
            poly_pow += 1;
        } else if (fn->kind == SYM_POW && sp->nodes[fn->left].kind == SYM_VAR &&
                   strcmp(sp->nodes[fn->left].var, var) == 0 &&
                   sp->nodes[fn->right].kind == SYM_NUM &&
                   fn->right >= 0 && sp->nodes[fn->right].num >= 1.0 &&
                   fabs(sp->nodes[fn->right].num - round(sp->nodes[fn->right].num)) < 1e-10) {
            poly_pow += (int)round(sp->nodes[fn->right].num);
        } else if (trans_id < 0) {
            trans_id = fid;
        } else if (trans_id2 < 0) {
            trans_id2 = fid;
        } else {
            sp->err = 1;
            return -1;
        }
    }

    if (trans_id2 >= 0) {
        if (poly_pow == 0) {
            int tp = sym_try_integrate_trig_pair(sp, var, trans_id, trans_id2,
                                                 scalar_id, has_num_scalar, scalar_val);
            if (tp >= 0) {
                return tp;
            }
        }
        sp->err = 1;
        return -1;
    }

    if (poly_pow > 5) { sp->err = 1; return -1; }

    if (trans_id < 0) {
        int xp1 = sym_div(sp, sym_var_pow(sp, var, poly_pow + 1), sym_num(sp, (double)(poly_pow + 1)));
        if (has_num_scalar) return sym_mul(sp, sym_num(sp, scalar_val), xp1);
        return sym_mul(sp, scalar_id, xp1);
    }

    if (poly_pow == 0) {
        int sub = sym_integrate(sp, trans_id, var);
        if (sp->err || sub < 0) return -1;
        if (has_num_scalar) return sym_mul(sp, sym_num(sp, scalar_val), sub);
        return sym_mul(sp, scalar_id, sub);
    }

    const SymNode *tn = &sp->nodes[trans_id];
    double a = 0.0, b = 0.0;

    if (poly_pow == 1) {
        double qa = 0.0, qb = 0.0, qc = 0.0;
        if ((tn->kind == SYM_EXP || tn->kind == SYM_SIN || tn->kind == SYM_COS) &&
            sym_match_quad_terms(sp, tn->left, var, &qa, &qb, &qc) &&
            fabs(qb) < 1e-10 && fabs(qa) > 1e-11) {
            if (tn->kind == SYM_EXP) {
                return sym_apply_scalar_over_den(sp, scalar_id, has_num_scalar, scalar_val,
                                                 trans_id, 2.0 * qa);
            }
            if (tn->kind == SYM_SIN) {
                int c_id = sym_alloc(sp, SYM_COS, tn->left, -1, 0.0, NULL);
                if (has_num_scalar) {
                    return sym_apply_scalar_over_den(sp, scalar_id, 1, -scalar_val,
                                                     c_id, 2.0 * qa);
                }
                return sym_apply_scalar_over_den(sp, scalar_id, 0, 1.0,
                                                 sym_neg(sp, c_id), 2.0 * qa);
            }
            int s_id = sym_alloc(sp, SYM_SIN, tn->left, -1, 0.0, NULL);
            return sym_apply_scalar_over_den(sp, scalar_id, has_num_scalar, scalar_val,
                                             s_id, 2.0 * qa);
        }
        if (tn->kind == SYM_POW && sp->nodes[tn->left].kind == SYM_VAR &&
            strcmp(sp->nodes[tn->left].var, "e") == 0 &&
            sym_match_quad_terms(sp, tn->right, var, &qa, &qb, &qc) &&
            fabs(qb) < 1e-10 && fabs(qa) > 1e-11) {
            return sym_apply_scalar_over_den(sp, scalar_id, has_num_scalar, scalar_val,
                                             trans_id, 2.0 * qa);
        }
    }

    if (tn->kind == SYM_SIN || tn->kind == SYM_COS) {
        if (sym_match_linear(sp, tn->left, var, &a, &b) && fabs(a) > 1e-11) {
            int res = sym_ibp_trig(sp, var, poly_pow, (tn->kind == SYM_SIN), tn->left, a);
            if (has_num_scalar) return sym_mul(sp, sym_num(sp, scalar_val), res);
            return sym_mul(sp, scalar_id, res);
        }
    }
    if (tn->kind == SYM_EXP && sym_match_linear(sp, tn->left, var, &a, &b) && fabs(a) > 1e-11) {
        return sym_ibp_exp(sp, var, poly_pow, trans_id, a, b, has_num_scalar, scalar_val, scalar_id);
    }
    if (tn->kind == SYM_POW && sp->nodes[tn->left].kind == SYM_VAR &&
        strcmp(sp->nodes[tn->left].var, "e") == 0 &&
        sym_match_linear(sp, tn->right, var, &a, &b) && fabs(a) > 1e-11) {
        return sym_ibp_exp(sp, var, poly_pow, trans_id, a, b, has_num_scalar, scalar_val, scalar_id);
    }
    if (tn->kind == SYM_LN && sp->nodes[tn->left].kind == SYM_VAR &&
        strcmp(sp->nodes[tn->left].var, var) == 0) {
        double m = (double)(poly_pow + 1);
        int ln_x = sym_alloc(sp, SYM_LN, sym_var(sp, var), -1, 0.0, NULL);
        int inner = sym_sub(sp, sym_mul(sp, sym_num(sp, m), ln_x), sym_num(sp, 1.0));
        int num = sym_mul(sp, sym_var_pow(sp, var, poly_pow + 1), inner);
        return sym_apply_scalar_over_den(sp, scalar_id, has_num_scalar, scalar_val, num, m * m);
    }

    sp->err = 1;
    return -1;
}

static int sym_integrate(SymPool *sp, int id, const char *var) {
    if (id < 0 || sp->err) return -1;
    if (!sym_has_var(sp, id, var)) {
        return sym_mul(sp, id, sym_var(sp, var));
    }
    const SymNode n = sp->nodes[id];
    switch (n.kind) {
    case SYM_VAR:
        return sym_div(sp, sym_pow(sp, sym_var(sp, var), sym_num(sp, 2.0)), sym_num(sp, 2.0));
    case SYM_NEG:
        return sym_neg(sp, sym_integrate(sp, n.left, var));
    case SYM_ADD:
        return sym_add(sp, sym_integrate(sp, n.left, var), sym_integrate(sp, n.right, var));
    case SYM_SUB:
        return sym_sub(sp, sym_integrate(sp, n.left, var), sym_integrate(sp, n.right, var));
    case SYM_MUL:
        return sym_integrate_mul(sp, id, var);
    case SYM_DIV:
        if (!sym_has_var(sp, n.right, var)) {
            return sym_div(sp, sym_integrate(sp, n.left, var), n.right);
        }
        if (!sym_has_var(sp, n.left, var)) {
            double a = 0.0, b = 0.0;
            SymKind dk = SYM_NUM;
            int darg = -1, de = 0;
            double da = 0.0, db = 0.0;
            if (sym_match_trig_pow(sp, n.right, var, &dk, &darg, &da, &db, &de)) {
                if (dk == SYM_COS && de == 1) {
                    return sym_mul(sp, n.left, sym_make_int_sec(sp, darg, da));
                }
                if (dk == SYM_SIN && de == 1) {
                    return sym_mul(sp, n.left, sym_make_int_csc(sp, darg, da));
                }
                if (dk == SYM_COS && de == 2) {
                    int t = sym_alloc(sp, SYM_TAN, darg, -1, 0.0, NULL);
                    return sym_div(sp, sym_mul(sp, n.left, t), sym_num(sp, da));
                }
                if (dk == SYM_SIN && de == 2) {
                    int c = sym_alloc(sp, SYM_COS, darg, -1, 0.0, NULL);
                    int s = sym_alloc(sp, SYM_SIN, darg, -1, 0.0, NULL);
                    return sym_neg(sp, sym_div(sp, sym_mul(sp, n.left, c), sym_mul(sp, sym_num(sp, da), s)));
                }
            }
            if (sym_match_linear(sp, n.right, var, &a, &b) && fabs(a) > 1e-11) {
                int ln_abs = sym_alloc(sp, SYM_LN,
                                       sym_alloc(sp, SYM_ABS, n.right, -1, 0.0, NULL),
                                       -1, 0.0, NULL);
                return sym_div(sp, sym_mul(sp, n.left, ln_abs), sym_num(sp, a));
            }
            double qa = 0.0, qb = 0.0, qc = 0.0;
            if (sym_match_quad_terms(sp, n.right, var, &qa, &qb, &qc) &&
                fabs(qb) < 1e-10 && qa > 1e-10 && qc > 1e-10) {
                if (fabs(qa - 1.0) < 1e-10) {
                    double r = sqrt(qc);
                    int arg = (fabs(r - 1.0) < 1e-10) ? sym_var(sp, var) : sym_div(sp, sym_var(sp, var), sym_num(sp, r));
                    int at = sym_alloc(sp, SYM_ATAN, arg, -1, 0.0, NULL);
                    return sym_div(sp, sym_mul(sp, n.left, at), sym_num(sp, r));
                }
                double k1 = sqrt(qa / qc);
                double k2 = sqrt(qa * qc);
                int at = sym_alloc(sp, SYM_ATAN, sym_mul(sp, sym_num(sp, k1), sym_var(sp, var)), -1, 0.0, NULL);
                return sym_div(sp, sym_mul(sp, n.left, at), sym_num(sp, k2));
            }
            if (sp->nodes[n.right].kind == SYM_POW &&
                sp->nodes[sp->nodes[n.right].left].kind == SYM_VAR &&
                strcmp(sp->nodes[sp->nodes[n.right].left].var, var) == 0 &&
                sp->nodes[n.right].right >= 0 &&
                sp->nodes[sp->nodes[n.right].right].kind == SYM_NUM) {
                double p = sp->nodes[sp->nodes[n.right].right].num;
                if (fabs(p - 1.0) < 1e-10) {
                    int ln_abs = sym_alloc(sp, SYM_LN,
                                           sym_alloc(sp, SYM_ABS, sym_var(sp, var), -1, 0.0, NULL),
                                           -1, 0.0, NULL);
                    return sym_mul(sp, n.left, ln_abs);
                }
                double np = 1.0 - p;
                return sym_div(sp, sym_mul(sp, n.left, sym_pow(sp, sym_var(sp, var), sym_num(sp, np))), sym_num(sp, np));
            }
        } else {
            /* Trig-ratio rules (Pythagorean & sec/csc powers) with optional constant factors. */
            {
                int lcore = -1, rcore = -1, lsym = -1, rsym = -1;
                double lk = 1.0, rk = 1.0;
                int lhk = 1, rhk = 1;
                sym_split_const_factor(sp, n.left, var, &lcore, &lk, &lhk, &lsym);
                sym_split_const_factor(sp, n.right, var, &rcore, &rk, &rhk, &rsym);
                SymKind nk = SYM_NUM, dk = SYM_NUM;
                int narg = -1, darg = -1, ne = 0, de = 0;
                double na = 0.0, nb = 0.0, da = 0.0, db = 0.0;
                if (sym_match_trig_pow(sp, lcore, var, &nk, &narg, &na, &nb, &ne) &&
                    sym_match_trig_pow(sp, rcore, var, &dk, &darg, &da, &db, &de) &&
                    sym_match_same_linear(na, nb, da, db)) {
                    int base_int = -1;
                    if (nk == SYM_SIN && ne == 2 && dk == SYM_COS && de == 1) {
                        int sec_i = sym_make_int_sec(sp, narg, 1.0);
                        int s = sym_alloc(sp, SYM_SIN, narg, -1, 0.0, NULL);
                        base_int = sym_div(sp, sym_sub(sp, sec_i, s), sym_num(sp, na));
                    } else if (nk == SYM_COS && ne == 2 && dk == SYM_SIN && de == 1) {
                        int csc_i = sym_make_int_csc(sp, narg, 1.0);
                        int c = sym_alloc(sp, SYM_COS, narg, -1, 0.0, NULL);
                        base_int = sym_div(sp, sym_add(sp, csc_i, c), sym_num(sp, na));
                    } else if (nk == SYM_SIN && ne == 1 && dk == SYM_COS && de >= 2) {
                        int c = sym_alloc(sp, SYM_COS, narg, -1, 0.0, NULL);
                        int cpow = (de == 2) ? c : sym_pow(sp, c, sym_num(sp, (double)(de - 1)));
                        base_int = sym_div(sp, sym_num(sp, 1.0),
                                           sym_mul(sp, sym_num(sp, na * (double)(de - 1)), cpow));
                    } else if (nk == SYM_COS && ne == 1 && dk == SYM_SIN && de >= 2) {
                        int s = sym_alloc(sp, SYM_SIN, narg, -1, 0.0, NULL);
                        int spow = (de == 2) ? s : sym_pow(sp, s, sym_num(sp, (double)(de - 1)));
                        base_int = sym_neg(sp, sym_div(sp, sym_num(sp, 1.0),
                                                       sym_mul(sp, sym_num(sp, na * (double)(de - 1)), spow)));
                    }
                    if (base_int >= 0) {
                        if (lhk && rhk && fabs(rk) > 1e-11) {
                            return sym_mul(sp, sym_num(sp, lk / rk), base_int);
                        }
                        int ln_node = lhk ? sym_num(sp, lk) : lsym;
                        int dn_node = rhk ? sym_num(sp, rk) : rsym;
                        return sym_mul(sp, sym_div(sp, ln_node, dn_node), base_int);
                    }
                }
            }
            /* Logarithmic derivative rule: integral(k * f'(x) / f(x)) dx = k * ln(abs(f(x))). */
            int saved_count = sp->count;
            int saved_err = sp->err;
            int d_den = sym_diff(sp, n.right, var);
            if (!sp->err && d_den >= 0) {
                static const double probes[5] = {-1.7, -0.43, 0.37, 1.13, 2.29};
                int n_ok = 0;
                int consistent = 1;
                double k_ref = 0.0;
                for (int pi = 0; pi < 5; pi++) {
                    int e1 = 0, e2 = 0;
                    double num_v = sym_eval_ast(sp, n.left, var, probes[pi], &e1);
                    double den_v = sym_eval_ast(sp, d_den, var, probes[pi], &e2);
                    if (e1 || e2 || !isfinite(num_v) || !isfinite(den_v) || fabs(den_v) < 1e-9) {
                        continue;
                    }
                    double ratio = num_v / den_v;
                    if (!isfinite(ratio)) {
                        consistent = 0;
                        break;
                    }
                    if (n_ok == 0) {
                        k_ref = ratio;
                    } else if (fabs(ratio - k_ref) > 1e-7 * (1.0 + fabs(k_ref))) {
                        consistent = 0;
                        break;
                    }
                    n_ok++;
                }
                if (consistent && n_ok >= 3 && fabs(k_ref) > 1e-11) {
                    int ln_abs = sym_alloc(sp, SYM_LN,
                                           sym_alloc(sp, SYM_ABS, n.right, -1, 0.0, NULL),
                                           -1, 0.0, NULL);
                    for (int q = 1; q <= 12; q++) {
                        double pq = k_ref * (double)q;
                        double rp = round(pq);
                        if (fabs(pq - rp) < 1e-8) {
                            return sym_apply_scalar_over_den(sp, -1, 1, rp, ln_abs, (double)q);
                        }
                    }
                    return sym_mul(sp, sym_num(sp, k_ref), ln_abs);
                }
            }
            sp->count = saved_count;
            sp->err = saved_err;
        }
        sp->err = 1;
        return -1;
    case SYM_POW: {
        double a = 0.0, b = 0.0;
        SymKind tk = SYM_NUM;
        int targ = -1, te = 0;
        double ta = 0.0, tb = 0.0;
        if (sym_match_trig_pow(sp, id, var, &tk, &targ, &ta, &tb, &te) && te == 2) {
            if (tk == SYM_SIN) {
                int s = sym_alloc(sp, SYM_SIN, targ, -1, 0.0, NULL);
                int c = sym_alloc(sp, SYM_COS, targ, -1, 0.0, NULL);
                return sym_div(sp, sym_sub(sp, targ, sym_mul(sp, s, c)), sym_num(sp, 2.0 * ta));
            }
            if (tk == SYM_COS) {
                int s = sym_alloc(sp, SYM_SIN, targ, -1, 0.0, NULL);
                int c = sym_alloc(sp, SYM_COS, targ, -1, 0.0, NULL);
                return sym_div(sp, sym_add(sp, targ, sym_mul(sp, s, c)), sym_num(sp, 2.0 * ta));
            }
            if (tk == SYM_TAN) {
                int t = sym_alloc(sp, SYM_TAN, targ, -1, 0.0, NULL);
                return sym_div(sp, sym_sub(sp, t, targ), sym_num(sp, ta));
            }
        }
        if (!sym_has_var(sp, n.right, var) && sym_match_linear(sp, n.left, var, &a, &b) && fabs(a) > 1e-11) {
            int ep_err = 0;
            double p = sym_eval_ast(sp, n.right, var, 0.0, &ep_err);
            if (!ep_err) {
                if (fabs(p + 1.0) < 1e-11) {
                    int ln_abs = sym_alloc(sp, SYM_LN,
                                           sym_alloc(sp, SYM_ABS, n.left, -1, 0.0, NULL),
                                           -1, 0.0, NULL);
                    return sym_div(sp, ln_abs, sym_num(sp, a));
                }
                return sym_div(sp, sym_pow(sp, n.left, sym_num(sp, p + 1.0)), sym_num(sp, a * (p + 1.0)));
            }
        }
        if (sp->nodes[n.left].kind == SYM_VAR && strcmp(sp->nodes[n.left].var, "e") == 0) {
            if (sym_match_linear(sp, n.right, var, &a, &b) && fabs(a) > 1e-11) {
                return sym_div(sp, id, sym_num(sp, a));
            }
        }
        sp->err = 1;
        return -1;
    }
    case SYM_SQRT: {
        double a = 0.0, b = 0.0;
        if (sym_match_linear(sp, n.left, var, &a, &b) && fabs(a) > 1e-11) {
            int exp32 = sym_div(sp, sym_num(sp, 3.0), sym_num(sp, 2.0));
            int num = sym_mul(sp, sym_num(sp, 2.0), sym_pow(sp, n.left, exp32));
            return sym_div(sp, num, sym_num(sp, 3.0 * a));
        }
        sp->err = 1;
        return -1;
    }
    case SYM_LN: {
        double a = 0.0, b = 0.0;
        if (sym_match_linear(sp, n.left, var, &a, &b) && fabs(a) > 1e-11) {
            int num = sym_sub(sp, sym_mul(sp, n.left, id), n.left);
            return sym_div(sp, num, sym_num(sp, a));
        }
        sp->err = 1;
        return -1;
    }
    case SYM_SIN: {
        double a = 0.0, b = 0.0;
        if (sym_match_linear(sp, n.left, var, &a, &b) && fabs(a) > 1e-11) {
            int c = sym_alloc(sp, SYM_COS, n.left, -1, 0.0, NULL);
            return sym_neg(sp, sym_div(sp, c, sym_num(sp, a)));
        }
        sp->err = 1;
        return -1;
    }
    case SYM_COS: {
        double a = 0.0, b = 0.0;
        if (sym_match_linear(sp, n.left, var, &a, &b) && fabs(a) > 1e-11) {
            int s = sym_alloc(sp, SYM_SIN, n.left, -1, 0.0, NULL);
            return sym_div(sp, s, sym_num(sp, a));
        }
        sp->err = 1;
        return -1;
    }
    case SYM_TAN: {
        double a = 0.0, b = 0.0;
        if (sym_match_linear(sp, n.left, var, &a, &b) && fabs(a) > 1e-11) {
            int c = sym_alloc(sp, SYM_COS, n.left, -1, 0.0, NULL);
            int ln_abs = sym_alloc(sp, SYM_LN,
                                   sym_alloc(sp, SYM_ABS, c, -1, 0.0, NULL),
                                   -1, 0.0, NULL);
            return sym_neg(sp, sym_div(sp, ln_abs, sym_num(sp, a)));
        }
        sp->err = 1;
        return -1;
    }
    case SYM_EXP: {
        double a = 0.0, b = 0.0;
        if (sym_match_linear(sp, n.left, var, &a, &b) && fabs(a) > 1e-11) {
            return sym_div(sp, id, sym_num(sp, a));
        }
        sp->err = 1;
        return -1;
    }
    default:
        sp->err = 1;
        return -1;
    }
}

/* =========================================================================
 * Polynomial Algebra (expand / factor) & Equation Solver (solve)
 * ========================================================================= */

#define POLY_MAX_DEG 6

typedef struct {
    double c[POLY_MAX_DEG + 1];
    int    deg;
} Poly;

static void poly_trim(Poly *p) {
    int d = POLY_MAX_DEG;
    while (d > 0 && fabs(p->c[d]) < 1e-10) {
        p->c[d] = 0.0;
        d--;
    }
    p->deg = d;
}

static int sym_to_poly(const SymPool *sp, int id, const char *var, Poly *out) {
    memset(out, 0, sizeof(*out));
    if (id < 0) return 0;
    const SymNode *n = &sp->nodes[id];
    switch (n->kind) {
    case SYM_NUM:
        out->c[0] = n->num;
        out->deg = 0;
        return 1;
    case SYM_VAR:
        if (strcmp(n->var, var) != 0) return 0;
        out->c[1] = 1.0;
        out->deg = 1;
        return 1;
    case SYM_NEG: {
        if (!sym_to_poly(sp, n->left, var, out)) return 0;
        for (int i = 0; i <= out->deg; i++) out->c[i] = -out->c[i];
        return 1;
    }
    case SYM_ADD:
    case SYM_SUB: {
        Poly a, b;
        if (!sym_to_poly(sp, n->left, var, &a) || !sym_to_poly(sp, n->right, var, &b)) return 0;
        double sign = (n->kind == SYM_ADD) ? 1.0 : -1.0;
        for (int i = 0; i <= POLY_MAX_DEG; i++) out->c[i] = a.c[i] + sign * b.c[i];
        poly_trim(out);
        return 1;
    }
    case SYM_MUL: {
        Poly a, b;
        if (!sym_to_poly(sp, n->left, var, &a) || !sym_to_poly(sp, n->right, var, &b)) return 0;
        if (a.deg + b.deg > POLY_MAX_DEG) return 0;
        for (int i = 0; i <= a.deg; i++) {
            for (int j = 0; j <= b.deg; j++) {
                out->c[i + j] += a.c[i] * b.c[j];
            }
        }
        poly_trim(out);
        return 1;
    }
    case SYM_DIV: {
        Poly a, b;
        if (!sym_to_poly(sp, n->left, var, &a) || !sym_to_poly(sp, n->right, var, &b)) return 0;
        if (b.deg != 0 || fabs(b.c[0]) < 1e-12) return 0;
        for (int i = 0; i <= a.deg; i++) out->c[i] = a.c[i] / b.c[0];
        out->deg = a.deg;
        poly_trim(out);
        return 1;
    }
    case SYM_POW: {
        if (sp->nodes[n->right].kind != SYM_NUM) return 0;
        double e = sp->nodes[n->right].num;
        if (e < 0 || fabs(e - round(e)) > 1e-9 || e > POLY_MAX_DEG) return 0;
        int k = (int)round(e);
        Poly base, cur;
        if (!sym_to_poly(sp, n->left, var, &base)) return 0;
        if (base.deg * k > POLY_MAX_DEG) return 0;
        memset(&cur, 0, sizeof(cur));
        cur.c[0] = 1.0;
        for (int p = 0; p < k; p++) {
            Poly next;
            memset(&next, 0, sizeof(next));
            for (int i = 0; i <= cur.deg; i++) {
                for (int j = 0; j <= base.deg; j++) {
                    next.c[i + j] += cur.c[i] * base.c[j];
                }
            }
            poly_trim(&next);
            cur = next;
        }
        *out = cur;
        return 1;
    }
    default:
        return 0;
    }
}

static void format_poly(const Poly *p, const char *var, char *buf, size_t cap) {
    size_t pos = 0;
    buf[0] = '\0';
    int first = 1;
    for (int d = p->deg; d >= 0; d--) {
        double c = p->c[d];
        if (fabs(c) < 1e-10) continue;
        double abs_c = fabs(c);
        char cs[32];
        nspire_format_num(abs_c, cs, sizeof(cs));

        if (first) {
            if (c < 0.0) sym_append(buf, cap, &pos, "-");
        } else {
            sym_append(buf, cap, &pos, (c >= 0.0) ? " + " : " - ");
        }
        first = 0;

        if (d == 0) {
            sym_append(buf, cap, &pos, cs);
        } else {
            if (fabs(abs_c - 1.0) >= 1e-9) {
                sym_append(buf, cap, &pos, cs);
                sym_append(buf, cap, &pos, "*");
            }
            sym_append(buf, cap, &pos, var);
            if (d > 1) {
                char ds[16];
                snprintf(ds, sizeof(ds), "^%d", d);
                sym_append(buf, cap, &pos, ds);
            }
        }
    }
    if (first) {
        snprintf(buf, cap, "0");
    }
}

static void detect_primary_var(const SymPool *sp, int id, char *out_var, size_t cap) {
    for (int i = 0; i < sp->count; i++) {
        if (sp->nodes[i].kind == SYM_VAR &&
            !ident_eq_ci(sp->nodes[i].var, strlen(sp->nodes[i].var), "pi") &&
            !ident_eq_ci(sp->nodes[i].var, strlen(sp->nodes[i].var), "e")) {
            snprintf(out_var, cap, "%.15s", sp->nodes[i].var);
            return;
        }
    }
    (void)id;
    snprintf(out_var, cap, "x");
}

static void append_linear_factor(char *buf, size_t cap, size_t *pos, const char *var, double root) {
    if (fabs(root) < 1e-10) {
        sym_append(buf, cap, pos, var);
        return;
    }
    char rs[32];
    nspire_format_num(fabs(root), rs, sizeof(rs));
    sym_append(buf, cap, pos, "(");
    sym_append(buf, cap, pos, var);
    sym_append(buf, cap, pos, (root > 0.0) ? " - " : " + ");
    sym_append(buf, cap, pos, rs);
    sym_append(buf, cap, pos, ")");
}

static int eval_factor_cmd(const char *arg, char *out_buf, size_t out_cap) {
    g_sym_pool.count = 0;
    g_sym_pool.err = 0;
    SymParser pr = { arg, &g_sym_pool, 0 };
    int root = sym_parse_expr(&pr);
    sym_skip_ws(&pr);
    if (g_sym_pool.err || *pr.p != '\0') return 0;

    char var[16];
    detect_primary_var(&g_sym_pool, root, var, sizeof(var));
    Poly poly;
    if (!sym_to_poly(&g_sym_pool, root, var, &poly)) {
        return 0;
    }

    int pow_x = 0;
    while (pow_x < poly.deg && fabs(poly.c[pow_x]) < 1e-10) {
        pow_x++;
    }
    if (pow_x > 0) {
        for (int i = 0; i <= poly.deg - pow_x; i++) {
            poly.c[i] = poly.c[i + pow_x];
        }
        poly.deg -= pow_x;
    }

    if (poly.deg <= 1) {
        if (pow_x == 0) {
            format_poly(&poly, var, out_buf, out_cap);
            return 1;
        }
        size_t pos = 0;
        out_buf[0] = '\0';
        double lead = (poly.deg == 1) ? poly.c[1] : poly.c[0];
        if (fabs(lead - 1.0) >= 1e-9) {
            char ls[32];
            nspire_format_num(lead, ls, sizeof(ls));
            sym_append(out_buf, out_cap, &pos, ls);
            sym_append(out_buf, out_cap, &pos, "*");
        }
        sym_append(out_buf, out_cap, &pos, var);
        if (pow_x > 1) {
            char ps[16];
            snprintf(ps, sizeof(ps), "^%d", pow_x);
            sym_append(out_buf, out_cap, &pos, ps);
        }
        if (poly.deg == 1) {
            double r = -poly.c[0] / poly.c[1];
            sym_append(out_buf, out_cap, &pos, "*");
            append_linear_factor(out_buf, out_cap, &pos, var, r);
        }
        return 1;
    }

    if (poly.deg == 2) {
        double a = poly.c[2], b = poly.c[1], c = poly.c[0];
        double disc = b * b - 4.0 * a * c;
        if (disc < -1e-10) {
            format_poly(&poly, var, out_buf, out_cap);
            return 1;
        }
        double sd = (disc > 0.0) ? sqrt(disc) : 0.0;
        double r1 = (-b - sd) / (2.0 * a);
        double r2 = (-b + sd) / (2.0 * a);
        if (r1 > r2) { double t = r1; r1 = r2; r2 = t; }

        size_t pos = 0;
        out_buf[0] = '\0';
        if (fabs(a + 1.0) < 1e-9) {
            sym_append(out_buf, out_cap, &pos, "-");
        } else if (fabs(a - 1.0) >= 1e-9) {
            char as[32];
            nspire_format_num(a, as, sizeof(as));
            sym_append(out_buf, out_cap, &pos, as);
            sym_append(out_buf, out_cap, &pos, "*");
        }
        if (pow_x > 0) {
            sym_append(out_buf, out_cap, &pos, var);
            if (pow_x > 1) {
                char ps[16];
                snprintf(ps, sizeof(ps), "^%d", pow_x);
                sym_append(out_buf, out_cap, &pos, ps);
            }
            sym_append(out_buf, out_cap, &pos, "*");
        }
        if (fabs(r1 - r2) < 1e-8) {
            append_linear_factor(out_buf, out_cap, &pos, var, r1);
            sym_append(out_buf, out_cap, &pos, "^2");
        } else {
            append_linear_factor(out_buf, out_cap, &pos, var, r1);
            sym_append(out_buf, out_cap, &pos, "*");
            append_linear_factor(out_buf, out_cap, &pos, var, r2);
        }
        return 1;
    }

    format_poly(&poly, var, out_buf, out_cap);
    return 1;
}

static void substitute_var_with_x(const char *src, const char *var, char *dst, size_t cap) {
    size_t j = 0;
    size_t vlen = strlen(var);
    for (size_t i = 0; src[i] != '\0' && j + 1 < cap; ) {
        if (isalpha((unsigned char)src[i]) || src[i] == '_') {
            size_t k = i;
            while (isalnum((unsigned char)src[k]) || src[k] == '_') k++;
            size_t tlen = k - i;
            if (tlen == vlen && strncmp(src + i, var, vlen) == 0) {
                dst[j++] = 'x';
            } else {
                size_t cpy = (tlen < cap - 1 - j) ? tlen : (cap - 1 - j);
                memcpy(dst + j, src + i, cpy);
                j += cpy;
            }
            i = k;
        } else {
            dst[j++] = src[i++];
        }
    }
    dst[j] = '\0';
}

static double eval_diff_lhs_rhs(const char *lhs_x, const char *rhs_x, double xv, int *err) {
    int e1 = 0, e2 = 0;
    double v1 = nspire_eval_expr(lhs_x, xv, 1, &e1);
    double v2 = rhs_x ? nspire_eval_expr(rhs_x, xv, 1, &e2) : 0.0;
    if (e1 || e2) {
        *err = e1 ? e1 : e2;
        return 0.0;
    }
    *err = 0;
    return v1 - v2;
}

static int eval_solve_cmd(const char *lhs_rhs, const char *var, char *out_buf, size_t out_cap) {
    char expr_copy[256];
    snprintf(expr_copy, sizeof(expr_copy), "%s", lhs_rhs);
    char *eq = strchr(expr_copy, '=');
    char *lhs = expr_copy;
    char *rhs = NULL;
    if (eq) {
        *eq = '\0';
        rhs = trim_ascii_inplace(eq + 1);
    }
    lhs = trim_ascii_inplace(lhs);

    char lhs_x[256], rhs_x[256];
    substitute_var_with_x(lhs, var, lhs_x, sizeof(lhs_x));
    if (rhs) substitute_var_with_x(rhs, var, rhs_x, sizeof(rhs_x));

    const char *rptr = rhs ? rhs_x : NULL;
    int e0 = 0, e1 = 0, em1 = 0, e2 = 0, ehalf = 0;
    double f0   = eval_diff_lhs_rhs(lhs_x, rptr, 0.0, &e0);
    double f1   = eval_diff_lhs_rhs(lhs_x, rptr, 1.0, &e1);
    double fm1  = eval_diff_lhs_rhs(lhs_x, rptr, -1.0, &em1);
    double f2   = eval_diff_lhs_rhs(lhs_x, rptr, 2.0, &e2);
    double fhalf= eval_diff_lhs_rhs(lhs_x, rptr, 0.5, &ehalf);

    if (!e0 && !e1 && !em1 && !e2 && !ehalf) {
        double a = 0.5 * (f1 + fm1) - f0;
        double b = 0.5 * (f1 - fm1);
        double c = f0;
        if (fabs((4.0 * a + 2.0 * b + c) - f2) < 1e-6 &&
            fabs((0.25 * a + 0.5 * b + c) - fhalf) < 1e-6) {
            if (fabs(a) < 1e-11) {
                if (fabs(b) < 1e-11) {
                    snprintf(out_buf, out_cap, "%s",
                             (fabs(c) < 1e-9) ? "all real numbers" : "no solution");
                    return 1;
                }
                char rs[32];
                nspire_format_num(-c / b, rs, sizeof(rs));
                snprintf(out_buf, out_cap, "%s = %s", var, rs);
                return 1;
            }

            double disc = b * b - 4.0 * a * c;
            if (disc > 1e-11) {
                double sd = sqrt(disc);
                double r1 = (-b - sd) / (2.0 * a);
                double r2 = (-b + sd) / (2.0 * a);
                if (r1 > r2) { double t = r1; r1 = r2; r2 = t; }
                char s1[32], s2[32];
                nspire_format_num(r1, s1, sizeof(s1));
                nspire_format_num(r2, s2, sizeof(s2));
                snprintf(out_buf, out_cap, "%s = %s or %s = %s", var, s1, var, s2);
                return 1;
            } else if (fabs(disc) <= 1e-11) {
                char sr[32];
                nspire_format_num(-b / (2.0 * a), sr, sizeof(sr));
                snprintf(out_buf, out_cap, "%s = %s", var, sr);
                return 1;
            } else {
                double re = -b / (2.0 * a);
                double im = sqrt(-disc) / fabs(2.0 * a);
                char sre[32], sim[32];
                nspire_format_num(re, sre, sizeof(sre));
                nspire_format_num(im, sim, sizeof(sim));
                snprintf(out_buf, out_cap, "%s = %s +/- %s*i", var, sre, sim);
                return 1;
            }
        }
    }

    /* Multi-start Newton-Raphson fallback for higher-degree / transcendental equations. */
    static const double seeds[] = {-10.0, -5.0, -2.0, -1.0, -0.3, 0.0, 0.3, 1.0, 2.0, 3.14159265, 5.0, 10.0};
    double roots[4];
    int n_roots = 0;
    for (int s = 0; s < (int)(sizeof(seeds) / sizeof(seeds[0])) && n_roots < 4; s++) {
        double x = seeds[s];
        for (int it = 0; it < 40; it++) {
            int ef = 0, ep = 0, em = 0;
            double fx = eval_diff_lhs_rhs(lhs_x, rptr, x, &ef);
            if (ef) break;
            if (fabs(fx) < 1e-9) break;
            double h = 1e-6 * (1.0 + fabs(x));
            double df = (eval_diff_lhs_rhs(lhs_x, rptr, x + h, &ep) -
                         eval_diff_lhs_rhs(lhs_x, rptr, x - h, &em)) / (2.0 * h);
            if (ep || em || fabs(df) < 1e-12) break;
            double step = fx / df;
            if (step > 5.0) step = 5.0;
            if (step < -5.0) step = -5.0;
            x -= step;
            if (fabs(step) < 1e-10) break;
        }
        int echk = 0;
        double fchk = eval_diff_lhs_rhs(lhs_x, rptr, x, &echk);
        if (!echk && isfinite(x) && fabs(fchk) < 1e-6) {
            int dup = 0;
            for (int k = 0; k < n_roots; k++) {
                if (fabs(roots[k] - x) < 1e-5) { dup = 1; break; }
            }
            if (!dup) roots[n_roots++] = x;
        }
    }

    if (n_roots == 0) {
        snprintf(out_buf, out_cap, "no real solution");
        return 0;
    }
    for (int i = 0; i < n_roots; i++) {
        for (int j = i + 1; j < n_roots; j++) {
            if (roots[j] < roots[i]) { double t = roots[i]; roots[i] = roots[j]; roots[j] = t; }
        }
    }
    size_t pos = 0;
    out_buf[0] = '\0';
    for (int i = 0; i < n_roots; i++) {
        char rs[32];
        nspire_format_num(roots[i], rs, sizeof(rs));
        if (i > 0) sym_append(out_buf, out_cap, &pos, " or ");
        sym_append(out_buf, out_cap, &pos, var);
        sym_append(out_buf, out_cap, &pos, " = ");
        sym_append(out_buf, out_cap, &pos, rs);
    }
    return 1;
}

/* =========================================================================
 * Argument Splitter, Limits, 2x2 Linear Systems & Embedded C CAS Dispatch
 * ========================================================================= */

static int split_top_args(const char *s, char out_args[4][192], int max_args) {
    int count = 0;
    int depth = 0;
    const char *start = s;
    for (const char *p = s; ; p++) {
        if (*p == '(' || *p == '{') {
            depth++;
        } else if (*p == ')' || *p == '}') {
            if (depth > 0) depth--;
        } else if ((*p == ',' && depth == 0) || *p == '\0') {
            if (count < max_args) {
                size_t len = (size_t)(p - start);
                if (len >= 192) len = 191;
                memcpy(out_args[count], start, len);
                out_args[count][len] = '\0';
                char *trimmed = trim_ascii_inplace(out_args[count]);
                if (trimmed != out_args[count]) {
                    memmove(out_args[count], trimmed, strlen(trimmed) + 1);
                }
                count++;
            }
            if (*p == '\0') break;
            start = p + 1;
        }
    }
    return count;
}

static void strip_braces_inplace(char *s) {
    size_t n = strlen(s);
    if (n >= 2 && s[0] == '{' && s[n - 1] == '}') {
        memmove(s, s + 1, n - 2);
        s[n - 2] = '\0';
        char *t = trim_ascii_inplace(s);
        if (t != s) memmove(s, t, strlen(t) + 1);
    }
}

static int find_and_sep_ci(const char *s, size_t *out_pos, size_t *out_len) {
    for (size_t i = 0; s[i] != '\0'; i++) {
        if (s[i] == ';') {
            *out_pos = i;
            *out_len = 1;
            return 1;
        }
    }
    size_t slen = strlen(s);
    for (size_t i = 0; i + 5 <= slen; i++) {
        if (isspace((unsigned char)s[i]) &&
            tolower((unsigned char)s[i + 1]) == 'a' &&
            tolower((unsigned char)s[i + 2]) == 'n' &&
            tolower((unsigned char)s[i + 3]) == 'd' &&
            isspace((unsigned char)s[i + 4])) {
            *out_pos = i;
            *out_len = 5;
            return 1;
        }
    }
    return 0;
}

static double sym_eval_ast2(const SymPool *sp, int id, const char *v1, double x1,
                            const char *v2, double x2, int *err) {
    if (id < 0 || *err) { *err = 1; return 0.0; }
    const SymNode *n = &sp->nodes[id];
    double l = 0.0, r = 0.0;
    switch (n->kind) {
    case SYM_NUM: return n->num;
    case SYM_VAR:
        if (strcmp(n->var, v1) == 0) return x1;
        if (strcmp(n->var, v2) == 0) return x2;
        if (ident_eq_ci(n->var, strlen(n->var), "pi")) return M_PI;
        if (ident_eq_ci(n->var, strlen(n->var), "e"))  return M_E;
        *err = 1;
        return 0.0;
    case SYM_NEG: return -sym_eval_ast2(sp, n->left, v1, x1, v2, x2, err);
    case SYM_ADD:
        l = sym_eval_ast2(sp, n->left, v1, x1, v2, x2, err);
        r = sym_eval_ast2(sp, n->right, v1, x1, v2, x2, err);
        return l + r;
    case SYM_SUB:
        l = sym_eval_ast2(sp, n->left, v1, x1, v2, x2, err);
        r = sym_eval_ast2(sp, n->right, v1, x1, v2, x2, err);
        return l - r;
    case SYM_MUL:
        l = sym_eval_ast2(sp, n->left, v1, x1, v2, x2, err);
        r = sym_eval_ast2(sp, n->right, v1, x1, v2, x2, err);
        return l * r;
    case SYM_DIV:
        l = sym_eval_ast2(sp, n->left, v1, x1, v2, x2, err);
        r = sym_eval_ast2(sp, n->right, v1, x1, v2, x2, err);
        if (fabs(r) < 1e-14) { *err = 2; return 0.0; }
        return l / r;
    default:
        *err = 1;
        return 0.0;
    }
}

static int parse_linear_eq_2var(const char *eq_in, const char *v1, const char *v2,
                                double *out_a, double *out_b, double *out_rhs) {
    char buf[192];
    snprintf(buf, sizeof(buf), "%s", eq_in);
    char *eq = strchr(buf, '=');
    char *lhs = buf;
    char *rhs = NULL;
    if (eq) {
        *eq = '\0';
        rhs = trim_ascii_inplace(eq + 1);
    }
    lhs = trim_ascii_inplace(lhs);

    g_sym_pool.count = 0;
    g_sym_pool.err = 0;
    SymParser pl = { lhs, &g_sym_pool, 0 };
    int ast_l = sym_parse_expr(&pl);
    sym_skip_ws(&pl);
    if (g_sym_pool.err || *pl.p != '\0') return 0;

    int ast_f = ast_l;
    if (rhs && rhs[0] != '\0') {
        SymParser pr = { rhs, &g_sym_pool, 0 };
        int ast_r = sym_parse_expr(&pr);
        sym_skip_ws(&pr);
        if (g_sym_pool.err || *pr.p != '\0') return 0;
        ast_f = sym_sub(&g_sym_pool, ast_l, ast_r);
    }
    if (g_sym_pool.err || ast_f < 0) return 0;

    int e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0;
    double c  = sym_eval_ast2(&g_sym_pool, ast_f, v1, 0.0, v2, 0.0, &e0);
    double f1 = sym_eval_ast2(&g_sym_pool, ast_f, v1, 1.0, v2, 0.0, &e1);
    double f2 = sym_eval_ast2(&g_sym_pool, ast_f, v1, 0.0, v2, 1.0, &e2);
    double f3 = sym_eval_ast2(&g_sym_pool, ast_f, v1, 2.0, v2, 3.0, &e3);
    double f4 = sym_eval_ast2(&g_sym_pool, ast_f, v1,-1.0, v2, 2.0, &e4);
    if (e0 || e1 || e2 || e3 || e4) return 0;

    double a = f1 - c;
    double b = f2 - c;
    if (fabs((2.0 * a + 3.0 * b + c) - f3) > 1e-6 ||
        fabs((-1.0 * a + 2.0 * b + c) - f4) > 1e-6) {
        return 0;
    }
    *out_a = a;
    *out_b = b;
    *out_rhs = -c;
    return 1;
}

static int eval_solve_system_2x2(const char *eq1, const char *eq2,
                                 const char *v1, const char *v2,
                                 char *out_buf, size_t out_cap) {
    double a1 = 0.0, b1 = 0.0, c1 = 0.0;
    double a2 = 0.0, b2 = 0.0, c2 = 0.0;
    if (!parse_linear_eq_2var(eq1, v1, v2, &a1, &b1, &c1) ||
        !parse_linear_eq_2var(eq2, v1, v2, &a2, &b2, &c2)) {
        snprintf(out_buf, out_cap, "system unsupported");
        return 0;
    }
    double det = a1 * b2 - a2 * b1;
    if (fabs(det) < 1e-11) {
        double dx = c1 * b2 - c2 * b1;
        double dy = a1 * c2 - a2 * c1;
        snprintf(out_buf, out_cap, "%s",
                 (fabs(dx) < 1e-9 && fabs(dy) < 1e-9) ? "infinite solutions" : "no solution");
        return 1;
    }
    double x = (c1 * b2 - c2 * b1) / det;
    double y = (a1 * c2 - a2 * c1) / det;
    if (fabs(x) < 1e-10) x = 0.0;
    if (fabs(y) < 1e-10) y = 0.0;
    char xs[32], ys[32];
    nspire_format_num(x, xs, sizeof(xs));
    nspire_format_num(y, ys, sizeof(ys));
    snprintf(out_buf, out_cap, "%s = %s, %s = %s", v1, xs, v2, ys);
    return 1;
}

static void snap_limit_format(double v, char *out_buf, size_t out_cap) {
    if (fabs(v) < 1e-5) {
        snprintf(out_buf, out_cap, "0");
        return;
    }
    double rv = round(v);
    if (fabs(v - rv) < 1e-5) {
        nspire_format_num(rv, out_buf, out_cap);
        return;
    }
    for (int q = 2; q <= 12; q++) {
        double pq = v * (double)q;
        double rp = round(pq);
        if (fabs(pq - rp) < 1e-5) {
            nspire_format_num(rp / (double)q, out_buf, out_cap);
            return;
        }
    }
    nspire_format_num(v, out_buf, out_cap);
}

/* Probe one-sided limit: returns 1=finite, 2=+inf, 3=-inf, 0=divergent/err. */
static int probe_one_side_limit(const char *expr_x, int mode_inf, double pt, double dir,
                                double *out_val) {
    static const double inf_pts[5] = {1e2, 1e3, 1e4, 1e5, 1e6};
    static const double fin_hs[5]  = {1e-1, 1e-2, 1e-3, 1e-4, 1e-5};
    double vals[5];
    int ok[5];
    for (int i = 0; i < 5; i++) {
        double xv = mode_inf ? (dir * inf_pts[i]) : (pt + dir * fin_hs[i]);
        int err = 0;
        double v = nspire_eval_expr(expr_x, xv, 1, &err);
        if (!err && isfinite(v)) {
            vals[i] = v;
            ok[i] = 1;
        } else {
            vals[i] = 0.0;
            ok[i] = 0;
        }
    }
    /* Check finite convergence across the last samples. */
    if (ok[2] && ok[3] && ok[4]) {
        double d1 = fabs(vals[3] - vals[2]);
        double d2 = fabs(vals[4] - vals[3]);
        double tol = 1e-4 * (1.0 + fabs(vals[4]));
        if (d2 < tol && (d2 <= d1 + 1e-9 || d2 < 1e-7)) {
            *out_val = vals[4];
            return 1;
        }
        if (fabs(vals[4]) > 1e7 && fabs(vals[4]) > 5.0 * fabs(vals[2])) {
            return (vals[4] > 0.0) ? 2 : 3;
        }
    }
    if (ok[1] && ok[2] && ok[3]) {
        double d1 = fabs(vals[2] - vals[1]);
        double d2 = fabs(vals[3] - vals[2]);
        double tol = 1e-4 * (1.0 + fabs(vals[3]));
        if (d2 < tol && d2 <= d1 + 1e-9) {
            *out_val = vals[3];
            return 1;
        }
        if (fabs(vals[3]) > 1e6 && fabs(vals[3]) > 5.0 * fabs(vals[1])) {
            return (vals[3] > 0.0) ? 2 : 3;
        }
    }
    return 0;
}

static int eval_limit_cmd(const char *expr_in, const char *var, const char *pt_str,
                          const char *dir_str, char *out_buf, size_t out_cap) {
    char expr_x[256];
    substitute_var_with_x(expr_in, var, expr_x, sizeof(expr_x));

    char pbuf[64];
    snprintf(pbuf, sizeof(pbuf), "%.63s", pt_str ? pt_str : "");
    char *ps = trim_ascii_inplace(pbuf);

    int is_pos_inf = (strcmp(ps, "inf") == 0 || strcmp(ps, "+inf") == 0 ||
                      strcmp(ps, "oo") == 0 || strcmp(ps, "+oo") == 0 ||
                      strcmp(ps, "infinity") == 0);
    int is_neg_inf = (strcmp(ps, "-inf") == 0 || strcmp(ps, "-oo") == 0 ||
                      strcmp(ps, "-infinity") == 0);

    if (is_pos_inf || is_neg_inf) {
        double val = 0.0;
        int st = probe_one_side_limit(expr_x, 1, 0.0, is_neg_inf ? -1.0 : 1.0, &val);
        if (st == 1) { snap_limit_format(val, out_buf, out_cap); return 1; }
        if (st == 2) { snprintf(out_buf, out_cap, "inf"); return 1; }
        if (st == 3) { snprintf(out_buf, out_cap, "-inf"); return 1; }
        snprintf(out_buf, out_cap, "does not exist");
        return 1;
    }

    int ep = 0;
    double pt = nspire_eval_expr(ps, 0.0, 0, &ep);
    if (ep || !isfinite(pt)) {
        snprintf(out_buf, out_cap, "limit syntax err");
        return 0;
    }

    int want_left = 1, want_right = 1;
    if (dir_str && dir_str[0] != '\0') {
        if (strcmp(dir_str, "+") == 0) want_left = 0;
        else if (strcmp(dir_str, "-") == 0) want_right = 0;
    }

    double vL = 0.0, vR = 0.0;
    int sL = want_left  ? probe_one_side_limit(expr_x, 0, pt, -1.0, &vL) : 0;
    int sR = want_right ? probe_one_side_limit(expr_x, 0, pt,  1.0, &vR) : 0;

    if (want_left && !want_right) {
        if (sL == 1) { snap_limit_format(vL, out_buf, out_cap); return 1; }
        if (sL == 2) { snprintf(out_buf, out_cap, "inf"); return 1; }
        if (sL == 3) { snprintf(out_buf, out_cap, "-inf"); return 1; }
        snprintf(out_buf, out_cap, "does not exist");
        return 1;
    }
    if (want_right && !want_left) {
        if (sR == 1) { snap_limit_format(vR, out_buf, out_cap); return 1; }
        if (sR == 2) { snprintf(out_buf, out_cap, "inf"); return 1; }
        if (sR == 3) { snprintf(out_buf, out_cap, "-inf"); return 1; }
        snprintf(out_buf, out_cap, "does not exist");
        return 1;
    }

    if (sL == 1 && sR == 1 && fabs(vL - vR) <= 1e-3 * (1.0 + fabs(vL))) {
        snap_limit_format(0.5 * (vL + vR), out_buf, out_cap);
        return 1;
    }
    if (sL == 2 && sR == 2) { snprintf(out_buf, out_cap, "inf"); return 1; }
    if (sL == 3 && sR == 3) { snprintf(out_buf, out_cap, "-inf"); return 1; }
    snprintf(out_buf, out_cap, "does not exist");
    return 1;
}

static double simpson_integrate(const char *expr_x, double a, double b, int *err) {
    const int steps = 200; /* even number of subintervals */
    double h = (b - a) / (double)steps;
    double sum = nspire_eval_expr(expr_x, a, 1, err);
    if (*err) return 0.0;
    sum += nspire_eval_expr(expr_x, b, 1, err);
    if (*err) return 0.0;
    for (int i = 1; i < steps; i++) {
        double fx = nspire_eval_expr(expr_x, a + (double)i * h, 1, err);
        if (*err) return 0.0;
        sum += ((i & 1) ? 4.0 : 2.0) * fx;
    }
    return (h / 3.0) * sum;
}

/*
 * Repair single-level parenthesis mismatches inside LLM-emitted two-argument
 * CAS calls like `diff(ln(cos(x))), x)` or `diff(sin(x^2/cos(x), x)` right
 * before the final `, <var>)`. No-op if parens are already balanced.
 */
static void repair_cas_cmd_parens(char *s, size_t cap) {
    if (!s || cap == 0) return;
    size_t slen = strlen(s);
    const char *lp = strchr(s, '(');
    if (!lp || lp == s || s[slen - 1] != ')') return;

    int depth = 0, min_depth = 0;
    for (const char *q = lp; *q != '\0'; q++) {
        if (*q == '(') depth++;
        else if (*q == ')') depth--;
        if (depth < min_depth) min_depth = depth;
    }
    if (depth == 0 && min_depth >= 0) return;

    size_t cmd_len = (size_t)(lp - s);
    int is_two_arg = ident_eq_ci(s, cmd_len, "diff") || ident_eq_ci(s, cmd_len, "d") ||
                     ident_eq_ci(s, cmd_len, "integrate") || ident_eq_ci(s, cmd_len, "int") ||
                     ident_eq_ci(s, cmd_len, "solve") || ident_eq_ci(s, cmd_len, "limit") ||
                     ident_eq_ci(s, cmd_len, "lim");
    if (!is_two_arg) return;

    char *comma = strrchr(s, ',');
    if (!comma || comma <= lp) return;
    /* Require a short variable/point suffix after the last comma. */
    const char *after = comma + 1;
    while (*after == ' ' || *after == '\t') after++;
    size_t tail_len = (size_t)((s + slen - 1) - after);
    if (tail_len == 0 || tail_len > 8) return;

    char out[256];
    if (depth > 0 && depth <= 3 && slen + (size_t)depth < cap && slen + (size_t)depth < sizeof(out)) {
        /* Missing ')' before `, var)` */
        size_t head = (size_t)(comma - s);
        memcpy(out, s, head);
        for (int i = 0; i < depth; i++) out[head + (size_t)i] = ')';
        snprintf(out + head + (size_t)depth, sizeof(out) - head - (size_t)depth, "%s", comma);
        snprintf(s, cap, "%s", out);
    } else if (depth < 0 && depth >= -3) {
        /* Extra ')' immediately before `, var)` */
        int to_drop = -depth;
        size_t head = (size_t)(comma - s);
        while (head > (size_t)(lp - s) + 1 && to_drop > 0) {
            if (s[head - 1] == ')') {
                head--;
                to_drop--;
            } else if (s[head - 1] == ' ' || s[head - 1] == '\t') {
                head--;
            } else {
                break;
            }
        }
        if (to_drop == 0 && head < sizeof(out)) {
            memcpy(out, s, head);
            snprintf(out + head, sizeof(out) - head, "%s", comma);
            snprintf(s, cap, "%s", out);
        }
    }
}

static int cas_eval_embedded(const char *expr_in, char *out_buf, size_t out_cap) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", expr_in ? expr_in : "");
    char *s = trim_ascii_inplace(buf);
    if (s[0] == '\0') {
        snprintf(out_buf, out_cap, "CAS empty");
        return 0;
    }
    repair_cas_cmd_parens(s, sizeof(buf));

    /* Check top-level call `cmd(args...)` where ')' is the final character and balanced. */
    const char *lp = strchr(s, '(');
    size_t slen = strlen(s);
    if (lp != NULL && lp > s && s[slen - 1] == ')') {
        int is_ident = 1;
        for (const char *q = s; q < lp; q++) {
            if (!isalnum((unsigned char)*q) && *q != '_') {
                is_ident = 0;
                break;
            }
        }
        int balanced = 1, depth = 0;
        for (const char *q = lp; *q != '\0'; q++) {
            if (*q == '(') depth++;
            else if (*q == ')') depth--;
            if (depth == 0 && *(q + 1) != '\0') {
                balanced = 0;
                break;
            }
        }
        if (is_ident && balanced && depth == 0) {
            size_t cmd_len = (size_t)(lp - s);
            char inner[256];
            size_t inner_len = slen - cmd_len - 2;
            if (inner_len >= sizeof(inner)) inner_len = sizeof(inner) - 1;
            memcpy(inner, lp + 1, inner_len);
            inner[inner_len] = '\0';

            char args[4][192];
            int argc = split_top_args(inner, args, 4);

            if (ident_eq_ci(s, cmd_len, "solve") && argc >= 1) {
                char eq_arg[192];
                snprintf(eq_arg, sizeof(eq_arg), "%s", args[0]);
                size_t elen = strlen(eq_arg);
                size_t sep_pos = 0, sep_len = 0;
                if (elen >= 2 && eq_arg[0] == '{' && eq_arg[elen - 1] == '}') {
                    strip_braces_inplace(eq_arg);
                    char eqs[4][192];
                    int neq = split_top_args(eq_arg, eqs, 4);
                    if (neq >= 2) {
                        char v1[32] = "x", v2[32] = "y";
                        if (argc >= 2 && args[1][0] != '\0') {
                            char varg[192];
                            snprintf(varg, sizeof(varg), "%s", args[1]);
                            strip_braces_inplace(varg);
                            char vs[4][192];
                            int nv = split_top_args(varg, vs, 4);
                            if (nv >= 1 && vs[0][0] != '\0') snprintf(v1, sizeof(v1), "%.31s", vs[0]);
                            if (nv >= 2 && vs[1][0] != '\0') snprintf(v2, sizeof(v2), "%.31s", vs[1]);
                            else if (argc >= 3 && args[2][0] != '\0') snprintf(v2, sizeof(v2), "%.31s", args[2]);
                        }
                        return eval_solve_system_2x2(eqs[0], eqs[1], v1, v2, out_buf, out_cap);
                    }
                } else if (find_and_sep_ci(eq_arg, &sep_pos, &sep_len)) {
                    char eq1[192], eq2[192];
                    size_t l1 = (sep_pos < sizeof(eq1) - 1) ? sep_pos : (sizeof(eq1) - 1);
                    memcpy(eq1, eq_arg, l1);
                    eq1[l1] = '\0';
                    snprintf(eq2, sizeof(eq2), "%s", eq_arg + sep_pos + sep_len);
                    char *e1t = trim_ascii_inplace(eq1);
                    char *e2t = trim_ascii_inplace(eq2);
                    const char *v1 = (argc >= 2 && args[1][0] != '\0') ? args[1] : "x";
                    const char *v2 = (argc >= 3 && args[2][0] != '\0') ? args[2] : "y";
                    return eval_solve_system_2x2(e1t, e2t, v1, v2, out_buf, out_cap);
                }
                const char *var = (argc >= 2 && args[1][0] != '\0') ? args[1] : "x";
                return eval_solve_cmd(args[0], var, out_buf, out_cap);
            }
            if ((ident_eq_ci(s, cmd_len, "limit") || ident_eq_ci(s, cmd_len, "lim")) && argc >= 3) {
                const char *dir = (argc >= 4 && args[3][0] != '\0') ? args[3] : NULL;
                return eval_limit_cmd(args[0], args[1], args[2], dir, out_buf, out_cap);
            }
            if ((ident_eq_ci(s, cmd_len, "diff") || ident_eq_ci(s, cmd_len, "d")) && argc >= 1) {
                const char *var = (argc >= 2 && args[1][0] != '\0') ? args[1] : "x";
                g_sym_pool.count = 0;
                g_sym_pool.err = 0;
                SymParser pr = { args[0], &g_sym_pool, 0 };
                int ast = sym_parse_expr(&pr);
                sym_skip_ws(&pr);
                if (g_sym_pool.err || *pr.p != '\0') {
                    snprintf(out_buf, out_cap, "diff syntax err");
                    return 0;
                }
                int d_ast = sym_diff(&g_sym_pool, ast, var);
                if (g_sym_pool.err || d_ast < 0) {
                    snprintf(out_buf, out_cap, "diff unsupported");
                    return 0;
                }
                d_ast = sym_simplify(&g_sym_pool, d_ast);
                if (g_sym_pool.err || d_ast < 0) {
                    snprintf(out_buf, out_cap, "diff unsupported");
                    return 0;
                }
                size_t pos = 0;
                out_buf[0] = '\0';
                sym_format(&g_sym_pool, d_ast, 0, out_buf, out_cap, &pos);
                return 1;
            }
            if ((ident_eq_ci(s, cmd_len, "integrate") || ident_eq_ci(s, cmd_len, "int")) && argc >= 1) {
                const char *var = (argc >= 2 && args[1][0] != '\0') ? args[1] : "x";
                if (argc >= 4) {
                    int ea = 0, eb = 0, ei = 0;
                    double a = nspire_eval_expr(args[2], 0.0, 0, &ea);
                    double b = nspire_eval_expr(args[3], 0.0, 0, &eb);
                    if (ea || eb) {
                        snprintf(out_buf, out_cap, "limit syntax err");
                        return 0;
                    }
                    /* Try exact symbolic antiderivative F(b) - F(a) first; fall back to Simpson. */
                    g_sym_pool.count = 0;
                    g_sym_pool.err = 0;
                    SymParser pr = { args[0], &g_sym_pool, 0 };
                    int ast = sym_parse_expr(&pr);
                    sym_skip_ws(&pr);
                    if (!g_sym_pool.err && *pr.p == '\0') {
                        int i_ast = sym_integrate(&g_sym_pool, ast, var);
                        if (!g_sym_pool.err && i_ast >= 0) {
                            int efa = 0, efb = 0;
                            double fa = sym_eval_ast(&g_sym_pool, i_ast, var, a, &efa);
                            double fb = sym_eval_ast(&g_sym_pool, i_ast, var, b, &efb);
                            if (!efa && !efb && isfinite(fb - fa)) {
                                nspire_format_num(fb - fa, out_buf, out_cap);
                                return 1;
                            }
                        }
                    }
                    char expr_x[256];
                    substitute_var_with_x(args[0], var, expr_x, sizeof(expr_x));
                    double val = simpson_integrate(expr_x, a, b, &ei);
                    if (ei) {
                        snprintf(out_buf, out_cap, "integral err");
                        return 0;
                    }
                    nspire_format_num(val, out_buf, out_cap);
                    return 1;
                }
                g_sym_pool.count = 0;
                g_sym_pool.err = 0;
                SymParser pr = { args[0], &g_sym_pool, 0 };
                int ast = sym_parse_expr(&pr);
                sym_skip_ws(&pr);
                if (g_sym_pool.err || *pr.p != '\0') {
                    snprintf(out_buf, out_cap, "int syntax err");
                    return 0;
                }
                int i_ast = sym_integrate(&g_sym_pool, ast, var);
                if (g_sym_pool.err || i_ast < 0) {
                    snprintf(out_buf, out_cap, "int unsupported");
                    return 0;
                }
                i_ast = sym_simplify(&g_sym_pool, i_ast);
                if (g_sym_pool.err || i_ast < 0) {
                    snprintf(out_buf, out_cap, "int unsupported");
                    return 0;
                }
                size_t pos = 0;
                out_buf[0] = '\0';
                sym_format(&g_sym_pool, i_ast, 0, out_buf, out_cap, &pos);
                return 1;
            }
            if (ident_eq_ci(s, cmd_len, "expand") && argc >= 1) {
                g_sym_pool.count = 0;
                g_sym_pool.err = 0;
                SymParser pr = { args[0], &g_sym_pool, 0 };
                int ast = sym_parse_expr(&pr);
                sym_skip_ws(&pr);
                if (g_sym_pool.err || *pr.p != '\0') {
                    snprintf(out_buf, out_cap, "expand syntax err");
                    return 0;
                }
                char var[16];
                detect_primary_var(&g_sym_pool, ast, var, sizeof(var));
                Poly poly;
                if (!sym_to_poly(&g_sym_pool, ast, var, &poly)) {
                    snprintf(out_buf, out_cap, "expand non-poly");
                    return 0;
                }
                format_poly(&poly, var, out_buf, out_cap);
                return 1;
            }
            if (ident_eq_ci(s, cmd_len, "factor") && argc >= 1) {
                if (!eval_factor_cmd(args[0], out_buf, out_cap)) {
                    snprintf(out_buf, out_cap, "factor unsupported");
                    return 0;
                }
                return 1;
            }
            if (ident_eq_ci(s, cmd_len, "abs") && argc == 1) {
                Cplx cv;
                if (!eval_complex_expr(args[0], &cv)) {
                    snprintf(out_buf, out_cap, "abs syntax err");
                    return 0;
                }
                double mag = c_abs(cv);
                char ms[32];
                nspire_format_num(mag, ms, sizeof(ms));
                double sq = mag * mag;
                double sq_r = round(sq);
                if (fabs(mag - round(mag)) > 1e-7 && fabs(sq - sq_r) < 1e-7 && sq_r > 0.0 && sq_r < 1e9) {
                    snprintf(out_buf, out_cap, "%s (sqrt(%.0f))", ms, sq_r);
                } else {
                    snprintf(out_buf, out_cap, "%s", ms);
                }
                return 1;
            }
            if ((ident_eq_ci(s, cmd_len, "angle") || ident_eq_ci(s, cmd_len, "arg")) && argc == 1) {
                Cplx cv;
                if (!eval_complex_expr(args[0], &cv)) {
                    snprintf(out_buf, out_cap, "angle syntax err");
                    return 0;
                }
                double rad = atan2(cv.im, cv.re);
                double deg = rad * (180.0 / M_PI);
                char ds[32], rs[32];
                nspire_format_num(deg, ds, sizeof(ds));
                nspire_format_num(rad, rs, sizeof(rs));
                snprintf(out_buf, out_cap, "%s deg (%s rad)", ds, rs);
                return 1;
            }
        }
    }

    /* Fall back cleanly to general complex/real scalar expression evaluation. */
    Cplx cv;
    if (eval_complex_expr(s, &cv)) {
        format_complex(cv, out_buf, out_cap);
        return 1;
    }

    int err = 0;
    double rval = nspire_eval_expr(s, 0.0, 0, &err);
    if (err == 0) {
        nspire_format_num(rval, out_buf, out_cap);
        return 1;
    }
    snprintf(out_buf, out_cap, "%s", (err == 2) ? "division by zero" : "CAS syntax error");
    return 0;
}

/* =========================================================================
 * TI-Nspire OS CAS Syntax Translator (Pure C, Host-Testable)
 * ========================================================================= */

static void cas_buf_append(char *dst, size_t cap, size_t *pos, const char *s) {
    if (!dst || cap == 0 || !s) return;
    while (*s != '\0' && *pos + 1 < cap) {
        dst[(*pos)++] = *s++;
    }
    dst[*pos] = '\0';
}

void cas_translate_to_ti_syntax(const char *expr, char *out_buf, size_t out_cap,
                                int use_unicode_ops) {
    if (!out_buf || out_cap == 0) return;
    out_buf[0] = '\0';
    if (!expr) return;

    size_t pos = 0;
    for (size_t i = 0; expr[i] != '\0' && pos + 1 < out_cap; ) {
        unsigned char c = (unsigned char)expr[i];
        int prev_is_id = (i > 0) && (isalnum((unsigned char)expr[i - 1]) || expr[i - 1] == '_');
        if (!prev_is_id && (isalpha(c) || c == '_')) {
            size_t j = i;
            while (isalnum((unsigned char)expr[j]) || expr[j] == '_') j++;
            size_t len = j - i;

            size_t k = j;
            while (expr[k] == ' ' || expr[k] == '\t') k++;
            int next_is_lparen = (expr[k] == '(');

            if (next_is_lparen &&
                (ident_eq_ci(expr + i, len, "integrate") || ident_eq_ci(expr + i, len, "int"))) {
                cas_buf_append(out_buf, out_cap, &pos, use_unicode_ops ? "\xE2\x88\xAB" : "integral");
                i = j;
                continue;
            }
            if (next_is_lparen &&
                (ident_eq_ci(expr + i, len, "diff") || ident_eq_ci(expr + i, len, "d"))) {
                cas_buf_append(out_buf, out_cap, &pos,
                               use_unicode_ops ? "\xF0\x9D\x91\x91" : "derivative");
                i = j;
                continue;
            }
            if (next_is_lparen && ident_eq_ci(expr + i, len, "lim")) {
                cas_buf_append(out_buf, out_cap, &pos, "limit");
                i = j;
                continue;
            }
            if (!next_is_lparen && ident_eq_ci(expr + i, len, "pi")) {
                cas_buf_append(out_buf, out_cap, &pos, "\xCF\x80");
                i = j;
                continue;
            }
            if (!next_is_lparen && ident_eq_ci(expr + i, len, "inf")) {
                cas_buf_append(out_buf, out_cap, &pos, "\xE2\x88\x9E");
                i = j;
                continue;
            }
            for (size_t t = i; t < j && pos + 1 < out_cap; t++) {
                out_buf[pos++] = expr[t];
            }
            out_buf[pos] = '\0';
            i = j;
        } else {
            out_buf[pos++] = (char)c;
            out_buf[pos] = '\0';
            i++;
        }
    }
}

/* =========================================================================
 * Tier 1: TI-Nspire OS Lua CAS Syscall Bridge (when active Lua state exists)
 * ========================================================================= */

#if !defined(NSPIRE_HOST_TEST)
static lua_State *g_cas_lua_state = NULL;
static int        g_cas_lua_fn_idx = 0;
static int        g_cas_has_intmask = 0;
static int        g_cas_saved_intmask = 0;
static char       g_cas_probe_info[48] = "";
static char       g_cas_backend_label[80] = "TI-OS Lua CAS";

void cas_set_lua_state(void *lua_state_ptr, int fn_stack_idx,
                       int has_intmask, int saved_intmask,
                       const char *probe_info) {
    g_cas_lua_state = (lua_State *)lua_state_ptr;
    g_cas_lua_fn_idx = (lua_state_ptr != NULL && fn_stack_idx > 0) ? fn_stack_idx : 0;
    g_cas_has_intmask = has_intmask ? 1 : 0;
    g_cas_saved_intmask = saved_intmask;
    if (probe_info && probe_info[0] != '\0') {
        snprintf(g_cas_probe_info, sizeof(g_cas_probe_info), "%.47s", probe_info);
    } else {
        g_cas_probe_info[0] = '\0';
    }
}

static lua_State *cas_active_lua_state(void) {
    if (g_cas_lua_state != NULL) {
        return g_cas_lua_state;
    }
    if (nl_hassyscall(nl_lua_getstate)) {
        return nl_lua_getstate();
    }
    return NULL;
}

static void sanitize_ti_math_utf8(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src[i] != '\0' && j + 6 < cap; ) {
        unsigned char c0 = (unsigned char)src[i];
        if (c0 < 0x80u) {
            if (c0 >= 0x20u && c0 <= 0x7Eu) {
                dst[j++] = (char)c0;
            }
            i++;
        } else if ((c0 & 0xE0u) == 0xC0u && src[i + 1] != '\0') {
            unsigned char c1 = (unsigned char)src[i + 1];
            uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(c1 & 0x3Fu);
            if (cp == 0x00B0u) { memcpy(dst + j, " deg", 4); j += 4; }
            else if (cp == 0x00B1u) { dst[j++] = '+'; dst[j++] = '/'; dst[j++] = '-'; }
            else if (cp == 0x00B2u) { dst[j++] = '^'; dst[j++] = '2'; }
            else if (cp == 0x00B3u) { dst[j++] = '^'; dst[j++] = '3'; }
            else if (cp == 0x00B7u) { dst[j++] = '*'; }
            else if (cp == 0x00D7u) { dst[j++] = '*'; }
            else if (cp == 0x00F7u) { dst[j++] = '/'; }
            else if (cp == 0x03B8u) { memcpy(dst + j, "theta", 5); j += 5; }
            else if (cp == 0x03C0u) { dst[j++] = 'p'; dst[j++] = 'i'; }
            i += 2;
        } else if ((c0 & 0xF0u) == 0xE0u && src[i + 1] != '\0' && src[i + 2] != '\0') {
            unsigned char c1 = (unsigned char)src[i + 1];
            unsigned char c2 = (unsigned char)src[i + 2];
            uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                          ((uint32_t)(c1 & 0x3Fu) << 6) |
                          (uint32_t)(c2 & 0x3Fu);
            if (cp == 0x2013u || cp == 0x2014u) { dst[j++] = '-'; }
            else if (cp == 0x2032u) { dst[j++] = '\''; }
            else if (cp == 0x2147u) { dst[j++] = 'e'; }
            else if (cp == 0x2148u) { dst[j++] = 'i'; }
            else if (cp == 0x2212u) { dst[j++] = '-'; }
            else if (cp == 0x221Au) { memcpy(dst + j, "sqrt", 4); j += 4; }
            else if (cp == 0x221Eu) { memcpy(dst + j, "inf", 3); j += 3; }
            else if (cp == 0x2223u) { dst[j++] = '|'; }
            else if (cp == 0x222Bu) { memcpy(dst + j, "int ", 4); j += 4; }
            else if (cp == 0x2264u) { dst[j++] = '<'; dst[j++] = '='; }
            else if (cp == 0x2265u) { dst[j++] = '>'; dst[j++] = '='; }
            else if (cp == 0x2260u) { dst[j++] = '!'; dst[j++] = '='; }
            i += 3;
        } else if ((c0 & 0xF8u) == 0xF0u && src[i + 1] && src[i + 2] && src[i + 3]) {
            unsigned char c1 = (unsigned char)src[i + 1];
            unsigned char c2 = (unsigned char)src[i + 2];
            unsigned char c3 = (unsigned char)src[i + 3];
            uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                          ((uint32_t)(c1 & 0x3Fu) << 12) |
                          ((uint32_t)(c2 & 0x3Fu) << 6) |
                          (uint32_t)(c3 & 0x3Fu);
            /* TI OS often emits Unicode math italic 'i' (U+1D456) or 'e' (U+1D452). */
            if (cp == 0x1D456u || cp == 0x02148u) dst[j++] = 'i';
            else if (cp == 0x1D452u || cp == 0x02147u) dst[j++] = 'e';
            i += 4;
        } else {
            i++;
        }
    }
    dst[j] = '\0';

    /* Strip surrounding whitespace and outer double quotes from string(...) output. */
    char *t = trim_ascii_inplace(dst);
    size_t len = strlen(t);
    if (len >= 2 && t[0] == '"' && t[len - 1] == '"') {
        t[len - 1] = '\0';
        t = trim_ascii_inplace(t + 1);
    }
    if (t != dst) {
        memmove(dst, t, strlen(t) + 1);
    }
}

static int try_ti_lua_eval_one(lua_State *L, const char *query, char *out_buf, size_t out_cap) {
    int top = lua_gettop(L);
    if (g_cas_lua_fn_idx > 0 && lua_type(L, g_cas_lua_fn_idx) == LUA_TFUNCTION) {
        lua_pushvalue(L, g_cas_lua_fn_idx);
    } else {
        lua_getfield(L, LUA_GLOBALSINDEX, "math");
        if (lua_type(L, -1) != LUA_TTABLE) {
            lua_settop(L, top);
            return 0;
        }
        lua_getfield(L, -1, "evalStr");
        if (lua_type(L, -1) != LUA_TFUNCTION) {
            lua_settop(L, top);
            return 0;
        }
    }
    lua_pushstring(L, query);
    if (g_cas_has_intmask) {
        TCT_Local_Control_Interrupts(g_cas_saved_intmask);
    }
    int pcall_rc = lua_pcall(L, 1, 2, 0);
    if (g_cas_has_intmask) {
        TCT_Local_Control_Interrupts(-1);
    }
    if (pcall_rc != 0) {
        lua_settop(L, top);
        return 0;
    }
    if (!lua_isstring(L, -2)) {
        lua_settop(L, top);
        return 0;
    }
    const char *raw = lua_tolstring(L, -2, NULL);
    if (!raw || raw[0] == '\0') {
        lua_settop(L, top);
        return 0;
    }
    sanitize_ti_math_utf8(raw, out_buf, out_cap);
    lua_settop(L, top);
    if (out_buf[0] == '\0' || strncmp(out_buf, "Error", 5) == 0 ||
        strncmp(out_buf, "undef", 5) == 0 || strcmp(out_buf, "false") == 0 ||
        strcmp(out_buf, "nil") == 0 || strncmp(out_buf, "???", 3) == 0) {
        return 0;
    }
    if (strncmp(out_buf, "int ", 4) == 0 || strncmp(out_buf, "integral(", 9) == 0) {
        snprintf(out_buf, out_cap, "no elementary form (TI-CAS)");
    }
    return 1;
}

static int try_ti_lua_cas(const char *expr, char *out_buf, size_t out_cap) {
    lua_State *L = cas_active_lua_state();
    if (!L || !expr || expr[0] == '\0') {
        return 0;
    }
    char ti_uni[320];
    cas_translate_to_ti_syntax(expr, ti_uni, sizeof(ti_uni), 1);
    if (try_ti_lua_eval_one(L, ti_uni, out_buf, out_cap)) {
        return 1;
    }
    char ti_eng[320];
    cas_translate_to_ti_syntax(expr, ti_eng, sizeof(ti_eng), 0);
    if (strcmp(ti_eng, ti_uni) != 0 &&
        try_ti_lua_eval_one(L, ti_eng, out_buf, out_cap)) {
        return 1;
    }
    char wrapped[360];
    snprintf(wrapped, sizeof(wrapped), "string(%s)", ti_uni);
    return try_ti_lua_eval_one(L, wrapped, out_buf, out_cap);
}
#else
void cas_set_lua_state(void *lua_state_ptr, int fn_stack_idx,
                       int has_intmask, int saved_intmask,
                       const char *probe_info) {
    (void)lua_state_ptr;
    (void)fn_stack_idx;
    (void)has_intmask;
    (void)saved_intmask;
    (void)probe_info;
}
#endif

const char *cas_backend_name(void) {
#if !defined(NSPIRE_HOST_TEST)
    if (cas_active_lua_state() != NULL) {
        if (g_cas_probe_info[0] != '\0') {
            snprintf(g_cas_backend_label, sizeof(g_cas_backend_label),
                     "TI-OS Lua CAS (%s)", g_cas_probe_info);
            return g_cas_backend_label;
        }
        return "TI-OS Lua CAS";
    }
#endif
    return "Embedded C CAS";
}

int cas_eval(const char *expr, char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) {
        return 0;
    }
    out_buf[0] = '\0';
#if !defined(NSPIRE_HOST_TEST)
    if (try_ti_lua_cas(expr, out_buf, out_cap)) {
        return 1;
    }
#endif
    return cas_eval_embedded(expr, out_buf, out_cap);
}
