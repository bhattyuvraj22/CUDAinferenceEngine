# CUDAinferenceEngine
A small transformer inference engine in plain C++ and CUDA, built from scratch.

## Status

- [x] Load a llama2.c checkpoint with `mmap`
- [x] CPU forward pass (the reference for the GPU version)
- [x] Greedy text generation
- [x] Tokenizer (text to tokens and back)
- [ ] Sampling (temperature, top-p)
- [ ] CUDA kernels
- [ ] Performance tuning

## Build

Needs a C++17 compiler and `make`.

    make

## Run

Put `stories15M.bin` and `tokenizer.bin` (from [llama2.c](https://github.com/karpathy/llama2.c)) in `models/`, then:

    make run

This writes a short story, always picking the highest-scoring token.

To start the story with your own words:

    ./build/engine models/stories15M.bin "Tom had a red ball"

Generation stops at the end of the story or after 100 tokens, including the prompt. Run it from the project folder, because `models/tokenizer.bin` is found relative to it.

## How it works

The tokenizer turns the prompt into token numbers, and turns the model's tokens back into text.

For each token: look up its embedding, run it through every layer, and score each token in the vocabulary.

Each layer is:

    x = x + attention(rmsnorm(x))
    x = x + feed_forward(rmsnorm(x))

Attention uses rotary position embeddings (RoPE) and a key/value cache. The feed-forward block uses SwiGLU.

## Layout

- `src/main.cpp`: loads the model and tokenizer, and runs the token loop
- `src/model/`: checkpoint loader
- `src/tokenizer/`: vocabulary loader, `encode` and `decode`
- `src/cpu/`: CPU reference implementation
    - `ops`: `matvec`, `rmsnorm`, `softmax`
    - `attention`: RoPE and multi-head attention
    - `feed_forward`: SwiGLU
    - `forward`: the full model, one token at a time
- `models/`: checkpoint and tokenizer files (not committed)
