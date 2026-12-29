#pragma once

#include "model/model.h"

// Runs the whole model for one token at position pos.
// logits receives vocab_size scores, one for each possible next token.
// Each cache holds n_layers * seq_len * n_kv_heads * head_size numbers.
void forward(float* logits, const Model& model, int token, int pos,
             float* key_cache, float* value_cache);
