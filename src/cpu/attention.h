#pragma once

#include "model/model.h"

// rotates each pair of numbers in v by an angle that depends on pos, in place
void rope(float* v, int len, int head_size, int pos);

// attention for one token at position pos, in one layer.
// wq, wk, wv, wo and the two caches must already point at that layer.
// Each cache holds seq_len rows of n_kv_heads * head_size numbers.
void attention(float* out, const float* x, const float* wq, const float* wk,
               const float* wv, const float* wo, float* key_cache, float* value_cache,
               const Config& config, int pos); 
