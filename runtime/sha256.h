#ifndef VELTA_SHA256_H
#define VELTA_SHA256_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool velta_has_sha_ni(void);

// Uses SHA-NI on x86-64 when the CPU has it. The portable version is the reference for tests.
void velta_sha256(const uint8_t *data, size_t size, uint8_t digest[32]);
void velta_sha256_portable(const uint8_t *data, size_t size, uint8_t digest[32]);
#endif
