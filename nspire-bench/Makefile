# Target selector:
#   make CX2=0   -> TI-Nspire CX CAS (original CX / CM)
#   make CX2=1   -> TI-Nspire CX II CAS (and post-2015 CX HW-W 240x320 models)
CX2 ?= 0

EXE      = bench
GCC      = nspire-gcc
LD       = nspire-ld
GENZEHN  = genzehn
MAKEPRG  = make-prg

# Optimization flags for the ARM926EJ-S (ARMv5TE) core:
# -O3 enables aggressive loop unrolling and register allocation across the
# inner dot-product loop.
# -marm selects full 32-bit ARM instructions (avoiding Thumb's restricted
# register set and lack of DSP multiply-accumulate forms).
# -march=armv5te enables ARM926EJ-S DSP integer multiply-accumulate
# instructions (e.g. MLA, SMLABB/SMLABT) instead of multi-instruction sequences.
GCCFLAGS  = -Wall -Wextra -O3 -marm -mcpu=arm926ej-s -msoft-float -funroll-loops
LDFLAGS   = -lnspireio -Wl,--no-warn-rwx-segments
ZEHNFLAGS = --name "$(EXE)"

# --uses-lcd-blit alignment:
# CX requires '--uses-lcd-blit false' (unless targeting post-2015 HW-W 240x320
# models), while CX II requires '--uses-lcd-blit true'. Mismatches or stale
# ndless_resources.tns versions can trigger ARM9 Data Abort resets.
ifeq ($(CX2),1)
	ZEHNFLAGS += --uses-lcd-blit true
else
	ZEHNFLAGS += --uses-lcd-blit false
endif

OBJS = bench.o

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
