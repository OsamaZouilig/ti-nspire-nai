#include <os.h>
#include <nspireio/nspireio.h>

/*
 * Minimal Ndless & libnspireio verification program.
 *
 * Note on nio_use_stdio() vs. nio_printf():
 * Current Ndless SDK libnspireio (v3.1) does not provide nio_use_stdio();
 * standard C stdio redirection is handled at link time via -Wl,--nspireio
 * (libsyscalls_nspireio.a). Calling nio_printf() directly after
 * nio_set_default(&console) is simpler, explicit, and avoids stdio
 * buffering or syscall-wrapper indirection.
 */
int main(void) {
    nio_console console;

    /* Initialize a full-screen console (black background, white text, auto-draw). */
    if (!nio_init(&console, NIO_MAX_COLS, NIO_MAX_ROWS, 0, 0,
                  NIO_COLOR_BLACK, NIO_COLOR_WHITE, true)) {
        return 1;
    }
    nio_set_default(&console);

    nio_printf("Ndless & libnspireio Verification\n");
    nio_printf("---------------------------------\n");
    nio_printf("[1/3] Ndless Zehn execution: OK\n");
    nio_printf("[2/3] libnspireio LCD rendering: OK\n");
    nio_printf("\nPress any key to test keypad input...\n");

    /* Flush any leftover Enter press from launching the .tns file. */
    wait_no_key_pressed();
    wait_key_pressed();

    nio_printf("[3/3] Keypad input: OK (keypress detected)\n");
    nio_printf("\nAll checks passed! Press any key to exit...\n");

    /* Wait for a fresh keypress and release so it does not bleed into My Documents. */
    wait_no_key_pressed();
    wait_key_pressed();
    wait_no_key_pressed();

    /* Flush, free console memory, and restore the OS screen buffer (nio_scrbuf_free). */
    nio_free(&console);
    return 0;
}
