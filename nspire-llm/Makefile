# Target selector:
#   make CX2=1   -> TI-Nspire CX II / CX II-T CAS (default v1.3 native UI)
#   make CX2=0   -> TI-Nspire CX / CX CAS (original CX / CM)
CX2 ?= 1

EXE       = nspire_llm
GCC       = nspire-gcc
LD        = nspire-ld
GENZEHN   = genzehn
MAKEPRG   = make-prg

GCCFLAGS  = -Wall -Wextra -O3 -marm -mcpu=arm926ej-s -msoft-float -DNSPIRE_CX2=$(CX2)
LDFLAGS   = -lm -Wl,--no-warn-rwx-segments
ZEHNFLAGS = --name "$(EXE)" --uses-lcd-blit true

OBJS = main.o ui.o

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
