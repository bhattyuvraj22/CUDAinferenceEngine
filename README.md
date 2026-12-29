# CUDAinferenceEngine
A small transformer inference engine in plain CUDA. 

## Build

    make

## Run

Put `stories15M.bin` in `models/`, then:

    make run

## Layout

- `src/`: engine code
- `models/`: checkpoints (not committed)
