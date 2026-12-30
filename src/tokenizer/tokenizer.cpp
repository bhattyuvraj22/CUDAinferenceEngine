#include "tokenizer/tokenizer.h"

#include <cstdio>
#include <fstream>

// loads a tokenizer from a binary file.
bool load_tokenizer(const char* path, int vocab_size, Tokenizer& tokenizer) {
    std::ifstream file(path, std::ios::binary);
    if(!file) {
        std::fprintf(stderr, "could not open tokenizer file %s\n", path);
        return false;
    }
    file.read(reinterpret_cast<char*>(&tokenizer.max_token_length),
              sizeof(tokenizer.max_token_length));
    tokenizer.pieces.resize(vocab_size);
    tokenizer.scores.resize(vocab_size);
    for(int i=0;i<vocab_size;i++){
        file.read(reinterpret_cast<char*>(&tokenizer.scores[i]), sizeof(tokenizer.scores[i]));
        int length = 0;
        file.read(reinterpret_cast<char*>(&length), sizeof(length));
        tokenizer.pieces[i].resize(length);
        file.read(tokenizer.pieces[i].data(), length);
        if(!file){
            std::fprintf(stderr, "error reading tokenizer file %s\n", path);
            return false;
        }
        
    }
    return true;
}

std::string decode(const Tokenizer& tokenizer, int prev_token, int token) {
    std::string pieces = tokenizer.pieces[token];
    if(prev_token == 1 && !pieces.empty() && pieces[0] == ' ') {
        pieces.erase(0, 1);
    }
    if(pieces.size() == 6 && pieces.compare(0, 3, "<0x") == 0) {
        int byte = std::stoi(pieces.substr(3, 2), nullptr, 16);
        return std::string(1, static_cast<char>(byte));
    }
    return pieces;
}
