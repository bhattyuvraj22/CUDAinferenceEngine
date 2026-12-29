#pragma once

// SwiGLU feed-forward for one token, in one layer.
// x and out hold dim numbers. w1 and w3 are (hidden_dim x dim),
// w2 is (dim x hidden_dim), all pointing at that layer.
void feed_forward(float* out, const float* x, const float* w1, const float* w2,
                    const float* w3, int dim, int hidden_dim);
