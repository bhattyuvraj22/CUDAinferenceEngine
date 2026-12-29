#include "cpu/ops.h"

#include <cmath>

// Multiply a table of numbers (w) by a list of numbers (x).
void matvec(float* out, const float* w, const float* x, int rows, int cols) {
    for(int r=0;r<rows;r++){
        float sum = 0.0f;
        for(int c=0;c<cols;c++){
            sum += w[r * cols + c] * x[c];
        }
        out[r] = sum;
    }
}

// Rescale a list of numbers (x) so its typical size is about 1, then multiply each one by its own weight.
void rmsnorm(float* out, const float* x, const float* weight, int n) {
    float sum = 0.0f;
    for(int i=0;i<n;i++){
        sum += x[i]*x[i];
    }
    sum /= n;
    float scale = 1.0f / std::sqrt(sum + 0.00001f) ;
    for(int i=0;i<n;i++){
        out[i] = x[i]*scale*weight[i];
    }
}

// Turn a list of scores (x) into probabilities, all positive, adding up to 1. 
void softmax(float* x, int n) {
    float max = x[0];
    for(int i=1;i<n;i++){
        if(max < x[i]){ max = x[i];}
    }
    float sum = 0.0f;
    for(int i=0;i<n;i++){
        x[i] = std::exp(x[i]-max);
        sum += x[i] ;
    }
    float inv = 1.0f/sum ;
    for(int i=0;i<n;i++){
        x[i] *= inv;
    }
}
