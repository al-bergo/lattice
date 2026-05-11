#ifndef LATTICE_TESTS_FAKES_HPP
#define LATTICE_TESTS_FAKES_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "model.hpp"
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

/*
 * Stand-in for lattice::Model in Decoder tests. Provides the subset
 * of Model's API that Decoder::generate calls (vocab_size, eos_token,
 * tokenize, forward_pass, get_logits) without loading a GGUF.
 *
 * tokenize ignores the prompt text and yields the hand-wired
 * prompt_tokens. forward_pass advances forward_calls; get_logits
 * returns scripted_logits[forward_calls - 1]. Decoder calls
 * forward_pass once at prefill and then once per generated token, so
 * scripted_logits[i] is the logit vector the decoder reads on
 * iteration i of its loop.
 */
struct MockModel {
    std::int32_t                    n_vocab       = 0;
    std::int32_t                    n_ctx         = 1 << 20;  // huge default,
                                                              // tests opt into
                                                              // small windows
    TokenId                         eos           = -1;
    std::vector<TokenId>            prompt_tokens;
    std::vector<std::vector<float>> scripted_logits;
    std::size_t                     forward_calls = 0;
    std::size_t                     reset_calls   = 0;

    std::int32_t vocab_size()   const { return n_vocab; }
    std::int32_t context_size() const { return n_ctx;   }
    TokenId      eos_token()    const { return eos;     }

    std::size_t tokenize(std::string_view /*text*/, Span<TokenId> out,
                         bool /*add_bos*/) const {
        std::copy(prompt_tokens.begin(), prompt_tokens.end(), out.begin());
        return prompt_tokens.size();
    }

    void forward_pass(Span<const TokenId> /*tokens*/) { ++forward_calls; }

    void reset_kv_cache() { ++reset_calls; forward_calls = 0; }

    /* Precondition: forward_pass has been called at least once. */
    Span<const float> get_logits() const {
        const auto& v = scripted_logits.at(forward_calls - 1);
        return {v.data(), v.size()};
    }
};

}  // namespace lattice

#endif  // LATTICE_TESTS_FAKES_HPP
