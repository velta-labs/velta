include abi.mk

CC ?= cc
CFLAGS ?= -O3
COMMON = -std=c11 -Wall -Wextra -Wpedantic -fno-fast-math -fvisibility=hidden
FLAGS = $(COMMON) -ffp-contract=off
FAST = $(COMMON) -ffp-contract=fast
CORE_FLAGS = -DVELTA_BUILD $(ABI_FLAGS) $(KERNEL_DEFS)
ASAN = -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
CORE = velta.c backend.c format.c plan.c sha256.c dispatch.c kernels_ref.c
HEADERS = $(ABI_DEPS) sha256.h

SYSTEM := $(shell uname -s)
ifeq ($(SYSTEM),Darwin)
# Apple Clang ships without OpenMP; use Homebrew libomp when present (OPENMP= disables).
LIBOMP_PREFIX := $(firstword $(wildcard /opt/homebrew/opt/libomp /usr/local/opt/libomp))
ifneq ($(LIBOMP_PREFIX),)
OPENMP ?= -Xpreprocessor -fopenmp -isystem $(LIBOMP_PREFIX)/include
ifneq ($(strip $(OPENMP)),)
LDLIBS += -L$(LIBOMP_PREFIX)/lib -Wl,-rpath,$(LIBOMP_PREFIX)/lib -lomp
endif
else
OPENMP ?=
endif
ASAN_OPTS := detect_leaks=0
LIB := libvelta.1.dylib
LINK := libvelta.dylib
SHARED := -dynamiclib -install_name @rpath/$(LIB)
RPATH := @loader_path
else
OPENMP ?= -fopenmp
ASAN_OPTS := detect_leaks=1
LIB := libvelta.so.1
LINK := libvelta.so
SHARED := -shared -Wl,-soname,$(LIB)
RPATH := $$ORIGIN
endif
ifeq ($(SYSTEM),Linux)
LDLIBS += -ldl
endif

# Kernels follow the compiler's target, so a cross compiler never selects host kernels.
# Override with ARCH=x86_64, ARCH=aarch64 or ARCH=none (portable reference only).
ARCH ?= $(firstword $(subst -, ,$(shell $(CC) -dumpmachine)))
ifeq ($(ARCH),x86_64)
KERNEL_DIR := ../kernels/x86
KERNEL_DEFS := -DVELTA_HAVE_X86_KERNELS
EXACT := exact_avx2
FAST_NAME := fast_avx2
EXACT_ARCH := -mavx2
FAST_ARCH := -mavx2 -mfma
HAVE_AVXVNNI := $(shell $(CC) -mavxvnni -x c -c /dev/null -o /dev/null 2>/dev/null && echo 1)
ifeq ($(HAVE_AVXVNNI),1)
ifneq ($(wildcard $(KERNEL_DIR)/fast_vnni.c),)
EXTRA_FAST_NAME := fast_vnni
EXTRA_FAST_ARCH := -mavx2 -mfma -mavxvnni
KERNEL_DEFS += -DVELTA_HAVE_X86_VNNI
endif
endif
else ifneq ($(filter aarch64 arm64,$(ARCH)),)
KERNEL_DIR := ../kernels/arm64
KERNEL_DEFS := -DVELTA_HAVE_ARM64_KERNELS
EXACT := exact_neon
FAST_NAME := fast_neon
EXACT_ARCH := -march=armv8-a+simd
FAST_ARCH := -march=armv8-a+simd
HAVE_DOTPROD := $(shell $(CC) -march=armv8.2-a+dotprod -x c -c /dev/null -o /dev/null 2>/dev/null && echo 1)
ifeq ($(HAVE_DOTPROD),1)
ifneq ($(wildcard $(KERNEL_DIR)/fast_sdot.c),)
EXTRA_FAST_NAME := fast_sdot
EXTRA_FAST_ARCH := -march=armv8.2-a+dotprod
KERNEL_DEFS += -DVELTA_HAVE_ARM64_SDOT
endif
endif
endif
# Source distributions without kernels/ build the portable runtime.
ifeq ($(wildcard $(KERNEL_DIR)/$(EXACT).c),)
KERNEL_DEFS :=
EXTRA_FAST_NAME :=
else
KERNEL_SRCS := $(wildcard $(KERNEL_DIR)/*.c $(KERNEL_DIR)/*.h $(KERNEL_DIR)/*.inc)
KERNEL_OBJS := $(EXACT).o $(FAST_NAME).o
KERNEL_ASAN_OBJS := $(EXACT)_asan.o $(FAST_NAME)_asan.o
ifneq ($(EXTRA_FAST_NAME),)
KERNEL_OBJS += $(EXTRA_FAST_NAME).o
KERNEL_ASAN_OBJS += $(EXTRA_FAST_NAME)_asan.o
endif
endif

.PHONY: all clean asan
all: $(LINK) velta-run

ifneq ($(KERNEL_OBJS),)
$(EXACT).o: $(KERNEL_DIR)/$(EXACT).c $(KERNEL_SRCS) $(HEADERS) Makefile
	$(CC) $(CFLAGS) $(FLAGS) $(OPENMP) -fPIC $(EXACT_ARCH) -c $< -o $@

$(FAST_NAME).o: $(KERNEL_DIR)/$(FAST_NAME).c $(KERNEL_SRCS) $(HEADERS) Makefile
	$(CC) $(CFLAGS) $(FAST) $(OPENMP) -fPIC $(FAST_ARCH) -c $< -o $@

$(EXACT)_asan.o: $(KERNEL_DIR)/$(EXACT).c $(KERNEL_SRCS) $(HEADERS) Makefile
	$(CC) $(ASAN) $(FLAGS) $(EXACT_ARCH) -c $< -o $@

$(FAST_NAME)_asan.o: $(KERNEL_DIR)/$(FAST_NAME).c $(KERNEL_SRCS) $(HEADERS) Makefile
	$(CC) $(ASAN) $(FAST) $(FAST_ARCH) -c $< -o $@
ifneq ($(EXTRA_FAST_NAME),)
$(EXTRA_FAST_NAME).o: $(KERNEL_DIR)/$(EXTRA_FAST_NAME).c $(KERNEL_SRCS) $(HEADERS) Makefile
	$(CC) $(CFLAGS) $(FAST) $(OPENMP) -fPIC $(EXTRA_FAST_ARCH) -c $< -o $@

$(EXTRA_FAST_NAME)_asan.o: $(KERNEL_DIR)/$(EXTRA_FAST_NAME).c $(KERNEL_SRCS) $(HEADERS) Makefile
	$(CC) $(ASAN) $(FAST) $(EXTRA_FAST_ARCH) -c $< -o $@
endif
endif

$(LIB): $(CORE) $(KERNEL_OBJS) $(HEADERS) Makefile
	$(CC) $(CFLAGS) $(FLAGS) $(CORE_FLAGS) $(OPENMP) -fPIC $(SHARED) $(CORE) $(KERNEL_OBJS) -lm $(LDLIBS) -o $@.$$$$ && mv $@.$$$$ $@

$(LINK): $(LIB)
	ln -sf $(LIB) $@

velta-run: velta_cli.c $(CORE) $(KERNEL_OBJS) $(HEADERS) Makefile
	$(CC) $(CFLAGS) $(FLAGS) $(CORE_FLAGS) $(OPENMP) velta_cli.c $(CORE) $(KERNEL_OBJS) -lm $(LDLIBS) -o $@

# Wheels ship this beside libvelta rather than a second copy of the runtime.
velta-run-shared: velta_cli.c sha256.c $(LINK) velta.h sha256.h Makefile
	$(CC) $(CFLAGS) $(FLAGS) velta_cli.c sha256.c -L. -lvelta -Wl,-rpath,'$(RPATH)' -o $@

asan: smoke.c $(CORE) $(KERNEL_ASAN_OBJS) $(HEADERS)
	$(CC) $(ASAN) $(FLAGS) $(CORE_FLAGS) smoke.c $(CORE) $(KERNEL_ASAN_OBJS) -lm $(LDLIBS) -o test_runtime
	ASAN_OPTIONS=$(ASAN_OPTS) UBSAN_OPTIONS=halt_on_error=1 ./test_runtime

clean:
	rm -f $(LINK) $(LIB) $(LIB).[0-9]* velta-run velta-run-shared test_runtime smoke.velta *.o
