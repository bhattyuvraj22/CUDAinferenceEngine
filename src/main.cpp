#include "cpu/forward.h"
#include "model/model.h"
#include "tokenizer/tokenizer.h"

#include <iostream>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s <model.bin> [prompt]\n", argv[0]);
        return 1;
    }

    Model model{};
    if (!load_model(argv[1], model)) {
        return 1;
    }

    Tokenizer tokenizer;
    if (!load_tokenizer("models/tokenizer.bin", model.config.vocab_size, tokenizer)) {
        return 1;
    }

    int dim = model.config.dim;
    int kv_dim = model.config.n_kv_heads * (dim / model.config.n_heads);
    int cache_size = model.config.n_layers * model.config.seq_len * kv_dim;

    std::vector<float> key_cache(cache_size);
    std::vector<float> value_cache(cache_size);
    std::vector<float> logits(model.config.vocab_size);

    std::string prompt = argc == 3 ? argv[2] : "";
    std::vector<int> tokens = encode(tokenizer, prompt);

    int token = tokens[0]; // start of text
    for(int pos=0;pos<100;pos++){
        forward(logits.data(), model, token, pos, key_cache.data(), value_cache.data());
    
        int max_i = 0;
        for(int i=0;i<model.config.vocab_size;i++){
            if(logits[max_i] < logits[i]) { max_i = i ;}
        }
        // while the prompt lasts, take its next token, not the model's choice
        if(pos + 1 < (int)tokens.size()){ max_i = tokens[pos + 1];}
        if(max_i == 1 || max_i == 2){ break ;}
        std::cout << decode(tokenizer, token, max_i) << std::flush;  
        token = max_i;
    }
    std::cout << "\n";

    return 0;
}
