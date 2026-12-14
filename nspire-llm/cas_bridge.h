#ifndef NSPIRE_LLM_CAS_BRIDGE_H
#define NSPIRE_LLM_CAS_BRIDGE_H

#include <stddef.h>

/*
 * cas_bridge.h — Extended Real Math Evaluator, Hybrid TI-Nspire CAS Bridge,
 *                and Plot Expression Sampler for nAI v2.2.
 *
 * Evaluation tiers for cas_eval():
 *   1. On TI-Nspire OS under an active Lua ScriptApp context (when
 *      nl_lua_getstate() != NULL), delegates via protected lua_pcall() to
 *      TI's native math.evalStr("string(<expr>)") engine and normalizes UTF-8
 *      output to ASCII.
 *   2. Standalone native .tns apps, non-CAS calculators, and NSPIRE_HOST_TEST:
 *      uses an embedded, crash-safe C symbolic CAS covering solve(), diff(),
 *      integrate() (elementary, linear substitution, arctan/sqrt, LIATE by
 *      parts, definite F(b)-F(a)), factor(), expand(), and complex arithmetic.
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

#endif /* NSPIRE_LLM_CAS_BRIDGE_H */
