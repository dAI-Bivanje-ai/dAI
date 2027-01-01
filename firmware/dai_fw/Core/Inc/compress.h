#pragma once

#include <stdint.h>

extern uint8_t output[512];

int compress(const int16_t *input, int n, int value_bits);
