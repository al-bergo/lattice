#ifndef LATTICE_HPP
#define LATTICE_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "arena.hpp"
#include "span.hpp"

namespace lattice {

using TokenId = int32_t;

struct ModelConfig {
    int32_t n_ctx = 2048;  // context window size
};

struct SamplerConfig {
    float temperature = 1.0f;  // 0 = greedy (argmax)
    float top_p = 0.9f;        // nucleus sampling threshold
    uint64_t seed = 0;         // 0 = use random seed
};

struct GenerateConfig {
    int32_t max_prompt_tokens = 1024;
    int32_t max_output_tokens = 256;
    SamplerConfig sampler;
};

/*
 * Wrapper around llama.cpp model and context. Owns all llama resources.
 * Use load() to construct; default constructor is private.
 */
class Model {
public:
    ~Model();

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;

    /*
     * Load a GGUF model from disk. Wraps llama_model_load_from_file() +
     * llama_init_from_model(). Throws std::runtime_error on failure.
     */
    static Model load(const std::string& model_path, const ModelConfig& config = {});

    /*
     * Wraps llama_tokenize(). Writes into out and returns the number of
     * tokens written. Throws if out is too small.
     */
    std::size_t tokenize(std::string_view text, Span<TokenId> out, bool add_bos = true) const;

    /*
     * Wraps llama_token_to_piece(), concatenating all pieces into a
     * single string.
     */
    std::string detokenize(Span<const TokenId> tokens) const;

    /*
     * Wraps llama_decode(). Updates the internal KV cache and computes
     * logits for the last token in the batch.
     */
    void forward_pass(Span<const TokenId> tokens);

    /*
     * Wraps llama_get_logits(). Returns a span of vocab_size floats
     * aliasing internal storage — valid only until the next forward pass.
     */
    Span<const float> get_logits() const;

    int32_t vocab_size() const;

    /*
     * Autoregressive generation. Tokenizes the prompt, prefills, then
     * samples tokens until max_output_tokens or EOS. Returned vector
     * contains generated tokens only — the prompt is not included.
     */
    std::vector<TokenId> generate(
        std::string_view prompt,
        Arena& arena,
        const GenerateConfig& config = {}
    );

private:
    Model();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lattice

#endif  // LATTICE_HPP
