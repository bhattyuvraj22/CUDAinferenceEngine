#include "model/model.h"

#include <iostream>
#include <sys/stat.h>
#include <fcntl.h>   // open
#include <unistd.h>  // close

#include <cstdio>

static bool map_file(const char* path, Model& model) {
    // 1. open the file
    int fd = open(path, O_RDONLY);
    if (fd == -1) {
        return false;
    }

    // 2. get the file size
    struct stat info;
    if (fstat(fd, &info) == -1) {
        close(fd);
        return false;
    }
    size_t file_size = info.st_size;

    // 3. check the size
    if (file_size < sizeof(Config) || (file_size - sizeof(Config)) % 4 != 0) {
        close(fd);
        return false;
    }

    // 4. map the file
    void* address = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if(address == MAP_FAILED){
        close(fd);
        return false ;
    }
    model.mapping = address ;
    model.mapping_size = file_size ;

    // 5. close the file
    close(fd);
    return true;
}

static void read_header(Model& model) {
    // 1. copy the header from model.mapping into model.config
    model.config = *reinterpret_cast<const Config*>(model.mapping);

    // 2. shared_weights is true if vocab_size is positive
    model.shared_weights = model.config.vocab_size > 0 ;

    // 3. make vocab_size positive
    if (!model.shared_weights) {
        model.config.vocab_size = -model.config.vocab_size ;
    }

    // 4. data starts right after the header
    const char* bytes = static_cast<const char*>(model.mapping);
    model.data = reinterpret_cast<const float*>(bytes + sizeof(Config));

    // 5. count the floats
    model.n_floats = (model.mapping_size - sizeof(Config)) / sizeof(float);
}   

static bool set_tensors(Model& model) {
    const Config& c = model.config;

    // sizes as size_t, so big models don't overflow
    size_t dim = c.dim;
    size_t hidden = c.hidden_dim;
    size_t layers = c.n_layers;
    size_t vocab = c.vocab_size;
    size_t head = dim / c.n_heads;
    size_t kv = c.n_kv_heads * head;

    const float* cursor = model.data;

    model.token_embedding = cursor;
    cursor += vocab * dim;

    model.rms_att = cursor;
    cursor += layers * dim;

    model.wq = cursor;
    cursor += layers * dim * dim;

    model.wk = cursor; 
    cursor += layers * kv * dim;

    model.wv = cursor;
    cursor += layers * kv * dim;

    model.wo = cursor;
    cursor += layers * dim * dim;

    model.rms_ffn = cursor;
    cursor += layers * dim;

    model.w1 = cursor;
    cursor += layers * hidden * dim;

    model.w2 = cursor;
    cursor += layers * dim * hidden;    

    model.w3 = cursor;
    cursor += layers * hidden * dim;

    model.rms_final = cursor;
    cursor += dim;

    // skip the old RoPE tables
    cursor += c.seq_len * head;

    // output layer
    if (model.shared_weights) {
        model.wcls = model.token_embedding;   
    } else {
        model.wcls = cursor;              
        cursor += vocab * dim;
    }

    return cursor == model.data + model.n_floats;
}

bool load_model(const char* path, Model& model) {
    if (!map_file(path, model)) {
        std::fprintf(stderr, "could not load %s\n", path);
        return false;
    }
    read_header(model);
    if (!set_tensors(model)) {
        std::fprintf(stderr, "tensor sizes don't match the file\n");
        return false;
    }
    std::cout << "dim " << model.config.dim << ", floats " << model.n_floats << '\n';
    std::cout << "wcls shared: " << (model.wcls == model.token_embedding) << '\n';
    return true;
}