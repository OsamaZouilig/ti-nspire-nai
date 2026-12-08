# Target selector:
#   make CX2=0   -> TI-Nspire CX CAS (original CX / CM)
#   make CX2=1   -> TI-Nspire CX II CAS (and post-2015 CX HW-W 240x320 models)
CX2 ?= 0

EXE      = libtest
GCC      = nspire-gcc
LD       = nspire-ld
GENZEHN  = genzehn
MAKEPRG  = make-prg

GCCFLAGS = -Wall -Wextra -Os -marm
LDFLAGS  = -lnspireio -Wl,--no-warn-rwx-segments
ZEHNFLAGS = --name "$(EXE)"

# --uses-lcd-blit alignment:
# Declares whether the Zehn binary uses the modern lcd_blit() API instead of
# legacy direct SCREEN_BASE_ADDRESS framebuffer writes. CX II requires
# '--uses-lcd-blit true' (and post-2015 CX HW-W 240x320 models also work with
# CX2=1 since current libnspireio uses lcd_blit() internally). Passing an
# incompatible flag causes the loader or program to touch invalid LCD/MMIO
# addresses and trigger an ARM9 Data Abort reset.
#
# ndless_resources.tns version alignment:
# The Zehn loader inside ndless_resources.tns on the calculator resolves
# OS-specific syscall tables and hardware/LCD addresses at launch. Running a
# binary built with an Ndless SDK revision newer than (or mismatched with) the
# installed ndless_resources.tns / OS version can jump to invalid addresses and
# trigger an immediate ARM9 Data Abort reboot.
ifeq ($(CX2),1)
	ZEHNFLAGS += --uses-lcd-blit true
else
	ZEHNFLAGS += --uses-lcd-blit false
endif

OBJS = main.o

.PHONY: all clean

all: $(EXE).tns

%.o: %.c
	$(GCC) $(GCCFLAGS) -c $< -o $@

$(EXE).elf: $(OBJS)
	$(LD) $^ -o $@ $(LDFLAGS)

$(EXE).tns: $(EXE).elf
	$(GENZEHN) --input $^ --output $@.zehn $(ZEHNFLAGS)
	$(MAKEPRG) $@.zehn $@
	rm -f $@.zehn

clean:
	rm -f $(OBJS) $(EXE).elf $(EXE).tns $(EXE).tns.zehn
