# Hash the shared declarations in a fixed order, independent of checkout path.
ABI_DIR := $(dir $(lastword $(MAKEFILE_LIST)))
ABI_HEADERS := $(addprefix $(ABI_DIR),ops.def velta.h kernels.h internal.h backend.h)
ABI_DEPS := $(ABI_HEADERS) $(ABI_DIR)abi.mk
ABI_MISSING := $(filter-out $(wildcard $(ABI_HEADERS)),$(ABI_HEADERS))
ifneq ($(ABI_MISSING),)
$(error Missing Velta ABI headers: $(ABI_MISSING))
endif
ABI_HASH := $(shell cat $(ABI_HEADERS) | ( \
    if command -v sha256sum >/dev/null; then sha256sum; \
    elif command -v shasum >/dev/null; then shasum -a 256; \
    else python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'; fi \
    ) | cut -c1-16)
ifeq ($(ABI_HASH),)
$(error Unable to compute Velta backend ABI hash)
endif
ABI_FLAGS := -DVELTA_BACKEND_ABI=0x$(ABI_HASH)ULL
