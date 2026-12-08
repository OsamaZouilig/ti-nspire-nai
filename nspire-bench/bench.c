#include <os.h>
#include <stdint.h>
#include <stdlib.h>
#include <nspireio/nspireio.h>

/*
 * TI-Nspire CX / CX II SP804 Dual-Timer 1 (0x900D0000) registers.
 * On both TI-Nspire CX and CX II (hwtype() >= 1), Timer 1 is clocked by
 * the 32,768 Hz crystal oscillator, giving ~30.5 us tick resolution
 * without depending on CPU frequency scaling (90/120/150/396 MHz).
 */
#define TIMER1_LOAD   (*(volatile uint32_t *)0x900D0000)
#define TIMER1_VALUE  (*(volatile uint32_t *)0x900D0004)
#define TIMER1_CTRL   (*(volatile uint32_t *)0x900D0008)
#define TIMER1_HZ     32768ULL

#define MAT_ROWS      512
#define MAT_COLS      512
#define BENCH_ITERS   1000
#define TOTAL_MACS    ((uint64_t)BENCH_ITERS * MAT_ROWS * MAT_COLS)

/*
 * Pure-integer INT8 matrix-vector multiplication kernel: int8 * int8 -> int32.
 * Marked noinline so the 1,000-iteration loop measures a realistic callable
 * GEMV kernel rather than folding across outer iterations.
 */
__attribute__((noinline))
static int32_t matvec_int8(const int8_t * __restrict W,
                           const int8_t * __restrict x,
                           int rows, int cols) {
    int32_t total = 0;

    for (int r = 0; r < rows; r++) {
        const int8_t *w_row = W + (size_t)r * (size_t)cols;
        int32_t acc = 0;

        for (int c = 0; c < cols; c++) {
            acc += (int32_t)w_row[c] * (int32_t)x[c];
        }
        total += acc;
    }
    return total;
}

int main(void) {
    nio_console console;

    if (!nio_init(&console, NIO_MAX_COLS, NIO_MAX_ROWS, 0, 0,
                  NIO_COLOR_BLACK, NIO_COLOR_WHITE, true)) {
        return 1;
    }
    nio_set_default(&console);

    nio_printf("Step 2: SDRAM Ceiling & INT8 MatMul Bench\n");
    nio_printf("=========================================\n\n");

    /* 1. Probe largest contiguous heap block from 54 MB down to 16 MB. */
    uint8_t *buf = NULL;
    uint32_t alloc_mb = 0;
    size_t alloc_bytes = 0;

    nio_printf("Probing contiguous malloc (54 -> 16 MB)...\n");
    for (uint32_t mb = 54; mb >= 16; mb -= 2) {
        size_t bytes = (size_t)mb * 1024u * 1024u;
        buf = (uint8_t *)malloc(bytes);
        if (buf != NULL) {
            alloc_mb = mb;
            alloc_bytes = bytes;
            break;
        }
    }

    if (buf == NULL) {
        nio_printf("ERROR: malloc failed even at 16 MB!\n");
        nio_printf("\nPress any key to exit...\n");
        wait_no_key_pressed();
        wait_key_pressed();
        wait_no_key_pressed();
        nio_free(&console);
        return 1;
    }

    nio_printf("Allocated: %lu MB (%lu bytes)\n",
               (unsigned long)alloc_mb, (unsigned long)alloc_bytes);

    /* 2. Write & read back a deterministic 32-bit pattern to verify real RAM. */
    volatile uint32_t *words = (volatile uint32_t *)buf;
    size_t word_count = alloc_bytes / sizeof(uint32_t);

    nio_printf("Verifying physical RAM backing...\n");
    for (size_t i = 0; i < word_count; i++) {
        words[i] = ((uint32_t)i * 2654435761u) ^ 0xA5A55A5Au;
    }

    uint32_t ram_checksum = 0;
    uint32_t mismatches = 0;
    for (size_t i = 0; i < word_count; i++) {
        uint32_t expected = ((uint32_t)i * 2654435761u) ^ 0xA5A55A5Au;
        uint32_t val = words[i];
        if (val != expected) {
            mismatches++;
        }
        ram_checksum = (ram_checksum << 1) | (ram_checksum >> 31);
        ram_checksum ^= val;
    }

    nio_printf("RAM Checksum: 0x%08lX (%s, errs=%lu)\n\n",
               (unsigned long)ram_checksum,
               (mismatches == 0) ? "OK" : "FAIL",
               (unsigned long)mismatches);

    /*
     * 3. Carve out 512x512 INT8 weight matrix (262,144 B) and 512-element
     *    activation vector (512 B) inside the verified SDRAM buffer.
     *    Values stay in [-63, 63] (non-zero) so int32_t accumulation never overflows.
     */
    int8_t *W = (int8_t *)buf;
    int8_t *x = (int8_t *)(buf + (size_t)MAT_ROWS * (size_t)MAT_COLS);

    for (size_t i = 0; i < (size_t)MAT_ROWS * (size_t)MAT_COLS; i++) {
        int8_t v = (int8_t)(((i * 13u + 7u) % 127u) - 63);
        W[i] = (v == 0) ? 1 : v;
    }
    for (size_t i = 0; i < (size_t)MAT_COLS; i++) {
        int8_t v = (int8_t)(((i * 29u + 3u) % 127u) - 63);
        x[i] = (v == 0) ? 1 : v;
    }

    nio_printf("Running 1000x INT8 MatMul (512x512)...\n");
    nio_printf("Total MACs: %lu\n", (unsigned long)TOTAL_MACS);

    /*
     * 4. Configure SP804 Timer 1 as a 32-bit free-running down-counter
     *    (enable=1, periodic=0/wrapping, int=0, prescale=/1, 32-bit=1 -> 0x82).
     */
    uint32_t saved_load = TIMER1_LOAD;
    uint32_t saved_ctrl = TIMER1_CTRL;

    TIMER1_CTRL = 0;
    TIMER1_LOAD = 0xFFFFFFFFu;
    TIMER1_CTRL = 0x82u;

    uint32_t t_start = TIMER1_VALUE;
    uint32_t bench_checksum = 0;

    for (int iter = 0; iter < BENCH_ITERS; iter++) {
        /* Memory barrier prevents -O3 from hoisting the loop-invariant call. */
        asm volatile("" : : "r"(W), "r"(x) : "memory");
        bench_checksum += (uint32_t)matvec_int8(W, x, MAT_ROWS, MAT_COLS);
    }

    uint32_t t_end = TIMER1_VALUE;

    /* Restore Timer 1 state before printing/exiting. */
    TIMER1_CTRL = 0;
    TIMER1_LOAD = saved_load;
    TIMER1_CTRL = saved_ctrl;

    uint32_t elapsed_ticks = t_start - t_end;
    if (elapsed_ticks == 0) {
        elapsed_ticks = 1;
    }

    /* Integer-only timing & throughput math (scaled by 100 for 2 decimal places). */
    uint64_t elapsed_ms = ((uint64_t)elapsed_ticks * 1000ULL) / TIMER1_HZ;
    uint64_t mmacs_x100 = (TOTAL_MACS * TIMER1_HZ) / ((uint64_t)elapsed_ticks * 10000ULL);
    uint64_t tok_s_x100 = mmacs_x100 / 30ULL; /* ~30M MACs/token for 15M-param model */

    nio_printf("Bench Checksum: 0x%08lX\n", (unsigned long)bench_checksum);
    nio_printf("Elapsed: %lu ms (%lu ticks @ 32768 Hz)\n",
               (unsigned long)elapsed_ms, (unsigned long)elapsed_ticks);
    nio_printf("Throughput: %lu.%02lu MMAC/s\n",
               (unsigned long)(mmacs_x100 / 100ULL),
               (unsigned long)(mmacs_x100 % 100ULL));
    nio_printf("Est. 15M-param LLM (~30M MACs/tok): %lu.%02lu tok/s\n",
               (unsigned long)(tok_s_x100 / 100ULL),
               (unsigned long)(tok_s_x100 % 100ULL));

    free(buf);

    nio_printf("\nPress any key to exit...\n");
    wait_no_key_pressed();
    wait_key_pressed();
    wait_no_key_pressed();

    nio_free(&console);
    return 0;
}
