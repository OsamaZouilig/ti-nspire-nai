# Target selector:
#   make CX2=0   -> TI-Nspire CX CAS (original CX / CM)
#   make CX2=1   -> TI-Nspire CX II CAS (and post-2015 CX HW-W 240x320 models)
CX2 ?= 0

EXE       = nspire_llm
GCC       = nspire-gcc
LD        = nspire-ld
GENZEHN   = genzehn
MAKEPRG   = make-prg

GCCFLAGS  = -Wall -Wextra -O3 -marm -mcpu=arm926ej-s -msoft-float -DNSPIRE_CX2=$(CX2)
LDFLAGS   = -lnspireio -lm -Wl,--no-warn-rwx-segments
ZEHNFLAGS = --name "$(EXE)"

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
