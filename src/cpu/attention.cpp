#include "cpu/attention.h"
#include "cpu/ops.h"

#include <cmath>
#include <vector>

// RoPE, tells the sequence of tokens, by rotating pairs of numbers.
void rope(float* v, int len, int head_size, int pos) {
    for(int i=0;i<len-1;i+=2){
        int j = i%head_size;
        float freq = 1.0f / std::pow(10000.0f, (float)j / head_size);
        float angle = pos*freq;
        float a = v[i];
        float b = v[i+1];
        v[i] = a*std::cos(angle)-b*std::sin(angle);
        v[i+1] = a*std::sin(angle)+b*std::cos(angle);
    }
}

// Converting static embeddings into contextual embeddings
void attention(float* out, const float* x,
               const float* wq, const float* wk, const float* wv, const float* wo,
               float* key_cache, float* value_cache,
               const Config& config, int pos) {
    int dim = config.dim;
    int head_size = dim / config.n_heads;
    int kv_dim = config.n_kv_heads * head_size;
    int share = config.n_heads / config.n_kv_heads;

    std::vector<float> q(dim);
    float* k = key_cache + pos * kv_dim;
    float* v = value_cache + pos * kv_dim;

    matvec(q.data(), wq, x, dim, dim);
    matvec(k, wk, x, kv_dim, dim);
    matvec(v, wv, x, kv_dim, dim);

    rope(q.data(), dim, head_size, pos);
    rope(k, kv_dim, head_size, pos);
    
    std::vector<float> mixed(dim);
    std::vector<float> scores(pos+1);

    for(int h=0;h<config.n_heads;h++){
        int q_start  = h * head_size;          
        int kv_start = (h / share) * head_size;
        for (int t = 0; t <= pos; t++) {
            const float* key = key_cache + t * kv_dim + kv_start;
            matvec(&scores[t], key, q.data() + q_start, 1, head_size);
            scores[t] /= std::sqrt((float)head_size);
        }
        softmax(scores.data(), pos + 1);
        for(int i=0;i<head_size;i++){
            float sum = 0.0f;
            for(int t=0;t<=pos;t++){
                const float* value = value_cache + t * kv_dim + kv_start;
                sum += scores[t] * value[i];
            }
            mixed[q_start + i] = sum;
        }
    }
    matvec(out, wo, mixed.data(), dim, dim);
}
