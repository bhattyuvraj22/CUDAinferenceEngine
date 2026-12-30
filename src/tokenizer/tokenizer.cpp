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

// Returns the number of the token whose text is piece, or -1 if there is none.
static int find_token(const Tokenizer& tokenizer, const std::string& piece) {
    for(int pos=0;pos<(int)tokenizer.pieces.size();pos++){
        if(tokenizer.pieces[pos] == piece){ return pos;}
    }
    return -1;
    return -1;
}

std::vector<int> encode(const Tokenizer& tokenizer, const std::string& text) {
    std::vector<int> tokens; 
    tokens.push_back(1);
    if(text.empty()){return tokens;}
    tokens.push_back(find_token(tokenizer, " "));

    std::size_t i = 0;
    while(i < text.size()) {
        std::string character;
        character += text[i++];
        while(i < text.size() && (text[i] & 0xC0) == 0x80) {
            character += text[i++];
        }
        int token = find_token(tokenizer, character);
        if(token != -1) {
            tokens.push_back(token);
        } else {
            for(char byte : character) {
                tokens.push_back(static_cast<unsigned char>(byte) + 3);
            }
        }
    }

    // Keep joining the best neighbouring pair until no pair is a token.
    while (true) {
        float best_score = 0;
        int best_token = -1;
        int position = -1;

        for (int j = 0; j + 1 < (int)tokens.size(); j++) {
            std::string joined = tokenizer.pieces[tokens[j]] + tokenizer.pieces[tokens[j + 1]];
            int token = find_token(tokenizer, joined);
            if (token != -1 && (position == -1 || tokenizer.scores[token] > best_score)) {
                best_score = tokenizer.scores[token];
                best_token = token;
                position = j;
            }
        }

        if (position == -1) {
            break;
        }
        tokens[position] = best_token;
        tokens.erase(tokens.begin() + position + 1);
    }
    return tokens;
}
