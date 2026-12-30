#pragma once

#include <string>
#include <vector>

// The vocabulary: token number i has the text pieces[i] and the score scores[i].
struct Tokenizer {
    int max_token_length = 0;
    std::vector<std::string> pieces;
    std::vector<float> scores;
};

// Returns true on success. vocab_size comes from the model.
bool load_tokenizer(const char* path, int vocab_size, Tokenizer& tokenizer);

// Returns the text for token. prev_token is the token that came before it.
std::string decode(const Tokenizer& tokenizer, int prev_token, int token);

// Returns the token numbers for text, starting with 1 (start of text).
std::vector<int> encode(const Tokenizer& tokenizer, const std::string& text);
