#pragma once

#include <sys/mman.h>

#include <cstddef>

// Header of a llama2.c checkpoint: 7 ints, in this order.
struct Config {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
};

struct Model {
    Config config{};
    bool shared_weights = false;

    // The mapped file. Model owns it.
    void* mapping = nullptr;
    std::size_t mapping_size = 0;

    // All the weights. Everything below points into the mapping.
    const float* data = nullptr;
    std::size_t n_floats = 0;

    const float* token_embedding = nullptr;  // (vocab_size, dim)

    // One block per layer, stored back to back.
    const float* rms_att = nullptr;  // (n_layers, dim)
    const float* wq = nullptr;       // (n_layers, dim, dim)
    const float* wk = nullptr;       // (n_layers, kv, dim)
    const float* wv = nullptr;       // (n_layers, kv, dim)
    const float* wo = nullptr;       // (n_layers, dim, dim)
    const float* rms_ffn = nullptr;  // (n_layers, dim)
    const float* w1 = nullptr;       // (n_layers, hidden_dim, dim)
    const float* w2 = nullptr;       // (n_layers, dim, hidden_dim)
    const float* w3 = nullptr;       // (n_layers, hidden_dim, dim)

    const float* rms_final = nullptr;  // (dim)
    const float* wcls = nullptr;       // (vocab_size, dim)

    Model() = default;

    ~Model() {
        if (mapping != nullptr) {
            munmap(mapping, mapping_size);
        }
    }

    // A copy would unmap the same memory a second time.
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
};

// Returns true on success.
bool load_model(const char* path, Model& model);
