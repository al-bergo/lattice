#ifndef LATTICE_TESTS_FAKES_HPP
#define LATTICE_TESTS_FAKES_HPP

#include <algorithm>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "lattice.hpp"
#include "span.hpp"

namespace lattice {

/*
 * Stand-in for lattice::Model in tests: satisfies the Tokenizer concept
 * Graph::bind_to_model expects (a tokenize method with the matching
 * signature) and returns a hand-wired token sequence per entity name,
 * so tests run without a real GGUF model file.
 */
struct FakeTokenizer {
    std::unordered_map<std::string, std::vector<TokenId>> table;

    std::size_t tokenize(std::string_view text, Span<TokenId> out,
                         bool /*add_bos*/) const {
        const auto& toks = table.at(std::string(text));
        std::copy(toks.begin(), toks.end(), out.begin());
        return toks.size();
    }
};

}  // namespace lattice

#endif  // LATTICE_TESTS_FAKES_HPP
