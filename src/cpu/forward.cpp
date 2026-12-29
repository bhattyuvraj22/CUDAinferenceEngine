#include "cpu/forward.h"
#include "cpu/attention.h"
#include "cpu/feed_forward.h"
#include "cpu/ops.h"

#include <vector>

// take input token and generate scores for all the 32k tokens(for stories15M.bin) in the vocabulary, using the model's weights.
void forward(float* logits, const Model& model, int token, int pos,
             float* key_cache, float* value_cache) {
    int dim = model.config.dim;
    int hidden = model.config.hidden_dim;
    int kv_dim = model.config.n_kv_heads * (dim / model.config.n_heads);

    std::vector<float> x(dim);
    std::vector<float> normed(dim);
    std::vector<float> result(dim);

    for(int i=0;i<dim;i++){ x[i] = model.token_embedding[token * dim + i];}

    for(int l=0;l<model.config.n_layers;l++){
        rmsnorm(normed.data(), x.data(), model.rms_att + l * dim, dim);
        attention(result.data(), normed.data(),model.wq + l * dim * dim, model.wk + l * kv_dim * dim, 
                  model.wv + l * kv_dim * dim,model.wo + l * dim * dim, key_cache + l * model.config.seq_len * kv_dim, 
                  value_cache + l * model.config.seq_len * kv_dim, model.config, pos);
        for (int i = 0; i < dim; i++) {
            x[i] += result[i];
        }
        rmsnorm(normed.data(), x.data(), model.rms_ffn + l * dim, dim);
        feed_forward(result.data(), normed.data(), model.w1 + l * hidden * dim, model.w2 + l * dim * hidden,
        model.w3 + l * hidden * dim, dim, hidden);
        for (int i = 0; i < dim; i++) {
            x[i] += result[i];
        }
    }

    rmsnorm(normed.data(), x.data(), model.rms_final, dim);
    matvec(logits, model.wcls, normed.data(), model.config.vocab_size, dim);
}
