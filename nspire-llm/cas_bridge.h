#ifndef NSPIRE_LLM_CAS_BRIDGE_H
#define NSPIRE_LLM_CAS_BRIDGE_H

#include <stddef.h>

/*
 * cas_bridge.h — Extended Real Math Evaluator, Hybrid TI-Nspire CAS Bridge,
 *                and Plot Expression Sampler for nAI v2.3.
 *
 * Evaluation tiers for cas_eval():
 *   1. On TI-Nspire OS under an active Lua ScriptApp context (when
 *      nl_lua_getstate() != NULL), delegates via protected lua_pcall() to
 *      TI's native math.evalStr("string(<expr>)") engine and normalizes UTF-8
 *      output to ASCII.
 *   2. Standalone native .tns apps, non-CAS calculators, and NSPIRE_HOST_TEST:
 *      uses an embedded, crash-safe C symbolic CAS covering solve() (linear,
 *      quadratic, Newton, and 2x2 linear systems), diff() with algebraic
 *      simplification, integrate() (elementary, tan, u-substitution,
 *      logarithmic derivative k*f'/f, arctan/sqrt, LIATE by parts, definite
 *      F(b)-F(a)), limit(), factor(), expand(), and complex arithmetic.
 */

/* Evaluate a scalar real expression, optionally binding variable `x = x_val` (`has_x != 0`). */
/* Sets `*err`: 0=ok, 1=syntax/depth, 2=division by zero, 3=non-finite/domain error. */
double nspire_eval_expr(const char *expr, double x_val, int has_x, int *err);

/* Format a floating-point scalar cleanly (exact integer when within 1e-9, else %.6g). */
void nspire_format_num(double val, char *buf, size_t cap);

/* Evaluate a symbolic CAS expression or command; returns 1 on success, 0 on error. */
int cas_eval(const char *expr, char *out_buf, size_t out_cap);

/* Return active CAS backend label ("TI-OS Lua CAS" or "Embedded C CAS"). */
const char *cas_backend_name(void);

/*
 * Translate SymPy/nAI CAS syntax (`integrate`, `int`, `diff`, `d`, `lim`,
 * `pi`, `inf`) into TI-Nspire OS CAS syntax:
 *   use_unicode_ops != 0 -> Unicode operators (∫, 𝑑, π, ∞)
 *   use_unicode_ops == 0 -> English keywords (`integral`, `derivative`, π, ∞)
 */
void cas_translate_to_ti_syntax(const char *expr, char *out_buf, size_t out_cap,
                                int use_unicode_ops);

/*
 * Register or clear the active Lua state, optional Lua eval callback stack
 * index (`fn_stack_idx > 0` calls `lua_pushvalue(L, fn_stack_idx)` instead of
 * looking up `_G.math.evalStr`), optional saved interrupt mask, and boot probe
 * diagnostic string when running as an Ndless luaext module (nAI_CAS.tns).
 */
void cas_set_lua_state(void *lua_state_ptr, int fn_stack_idx,
                       int has_intmask, int saved_intmask,
                       const char *probe_info);

#endif /* NSPIRE_LLM_CAS_BRIDGE_H */
