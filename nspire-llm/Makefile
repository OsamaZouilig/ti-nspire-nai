# Target selector for nAI v2.3 (Q4_0 / Q8_0 + Unslop Graphite RGB565 Notebook UI + CAS/Plot + /bench):
#   make CX2=1   -> TI-Nspire CX II / CX II-T CAS (default release target)
#   make CX2=0   -> Original TI-Nspire CX / CX CAS
# --uses-lcd-blit true enables RGB565 framebuffer blitting under Ndless 5.x+.
CX2 ?= 1

EXE       = nspire_llm
GCC       = nspire-gcc
LD        = nspire-ld
GENZEHN   = genzehn
MAKEPRG   = make-prg
LUNA      = "$(shell nspire-tools path)/tools/luna/luna"

GCCFLAGS  = -Wall -Wextra -O3 -marm -mcpu=arm926ej-s -mtune=arm926ej-s -msoft-float -fomit-frame-pointer -funroll-loops -DNSPIRE_CX2=$(CX2)
UIFLAGS   = -Wall -Wextra -Os -marm -mcpu=arm926ej-s -mtune=arm926ej-s -msoft-float -DNSPIRE_CX2=$(CX2)
LDFLAGS   = -lm -Wl,--no-warn-rwx-segments
ZEHNFLAGS = --name "$(EXE)" --uses-lcd-blit true

OBJS = main.o ui.o cas_bridge.o

.PHONY: all clean

all: $(EXE).tns $(EXE).luax.tns nAI_CAS.tns

main.o: main.c ui.h cas_bridge.h
	$(GCC) $(GCCFLAGS) -c $< -o $@

%.o: %.c
	$(GCC) $(UIFLAGS) -c $< -o $@

$(EXE).elf: $(OBJS)
	$(LD) $^ -o $@ $(LDFLAGS)

$(EXE).tns: $(EXE).elf
	$(GENZEHN) --input $^ --output $@.zehn $(ZEHNFLAGS)
	$(MAKEPRG) $@.zehn $@
	rm -f $@.zehn

$(EXE).luax.tns: $(EXE).tns
	cp $< $@

nAI_CAS.tns: nAI_CAS.lua
	$(LUNA) $< $@

clean:
	rm -f $(OBJS) $(EXE).elf $(EXE).tns $(EXE).luax.tns nAI_CAS.tns $(EXE).tns.zehn
