#pragma once

// out[rows] = w[rows x cols] * x[cols], with w stored row by row
void matvec(float* out, const float* w, const float* x, int rows, int cols);

// out[n] = x / sqrt(mean(x^2) + 1e-5) * weight
void rmsnorm(float* out, const float* x, const float* weight, int n);

// turns the n scores in x into probabilities that add up to 1, in place
void softmax(float* x, int n);
