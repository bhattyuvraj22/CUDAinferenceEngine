# CUDAinferenceEngine
A small transformer inference engine in plain C++ and CUDA, built from scratch.

## Status

- [x] Load a llama2.c checkpoint with `mmap`
- [x] CPU forward pass (the reference for the GPU version)
- [x] Greedy token generation
- [ ] Tokenizer (the output is token numbers for now)
- [ ] Sampling (temperature, top-p)
- [ ] CUDA kernels
- [ ] Performance tuning

## Build

Needs a C++17 compiler and `make`.

    make

## Run

Put `stories15M.bin` in `models/`, then:

    make run

This prints 100 token numbers, starting from the start-of-text token and always picking the highest score.

## How it works

For each token: look up its embedding, run it through every layer, and score each token in the vocabulary.

Each layer is:

    x = x + attention(rmsnorm(x))
    x = x + feed_forward(rmsnorm(x))

Attention uses rotary position embeddings (RoPE) and a key/value cache. The feed-forward block uses SwiGLU.

## Layout

- `src/main.cpp`: loads the model and runs the token loop
- `src/model/`: checkpoint loader
- `src/cpu/`: CPU reference implementation
    - `ops`: `matvec`, `rmsnorm`, `softmax`
    - `attention`: RoPE and multi-head attention
    - `feed_forward`: SwiGLU
    - `forward`: the full model, one token at a time
- `models/`: checkpoints (not committed)
