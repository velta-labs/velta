include ../../runtime/abi.mk

NVCC ?= $(or $(shell command -v nvcc),/opt/cuda/bin/nvcc)
ARCH ?= -gencode arch=compute_80,code=sm_80 \
        -gencode arch=compute_86,code=sm_86 \
        -gencode arch=compute_87,code=sm_87 \
        -gencode arch=compute_89,code=sm_89 \
        -gencode arch=compute_90,code=sm_90 \
        -gencode arch=compute_90,code=compute_90
# Release packages set LINEINFO= to drop source line tables.
LINEINFO ?= -lineinfo
NVCC_THREADS ?= 0
FLAGS = -std=c++17 -O3 $(LINEINFO) --threads $(NVCC_THREADS) -Xcompiler=-fPIC,-fvisibility=hidden,-Wall,-Wextra $(ARCH) -I../../runtime
OBJECTS = backend.o exact.o fast.o

libvelta_cuda.so: $(OBJECTS)
	$(NVCC) -shared $(OBJECTS) -o $@.$$$$ && mv $@.$$$$ $@

backend.o: FLAGS += $(ABI_FLAGS)
exact.o: MATH = --fmad=false --ftz=false --prec-div=true --prec-sqrt=true
fast.o: MATH = --fmad=true
%.o: %.cu $(wildcard *.cuh) $(ABI_DEPS) Makefile
	$(NVCC) $(FLAGS) $(MATH) -c $< -o $@

.PHONY: clean
clean:
	rm -f $(OBJECTS) libvelta_cuda.so libvelta_cuda.so.[0-9]*
