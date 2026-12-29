#include "model/model.h"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <model.bin>\n", argv[0]);
        return 1;
    }

    Model model{};
    return load_model(argv[1], model) ? 0 : 1;
}
