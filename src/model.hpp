#ifndef LATTICE_MODEL_HPP
#define LATTICE_MODEL_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "config.hpp"
#include "span.hpp"

namespace lattice {

using TokenId = int32_t;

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
     * Drop all KV-cache state so the next forward_pass starts from an
     * empty context. Call between unrelated input sequences when
     * reusing one Model instance.
     */
    void reset_kv_cache();

    /*
     * Wraps llama_get_logits(). Returns a span of vocab_size floats
     * aliasing internal storage — valid only until the next forward pass.
     */
    Span<const float> get_logits() const;

    int32_t vocab_size() const;

    /*
     * Wraps llama_n_ctx(). Returns max number of tokens the KV cache
     * can hold before llama_decode() runs out of room. 
     */
    int32_t context_size() const;

    /*
     * Wraps llama_vocab_eos(). End-of-sequence token id for the
     * model's vocabulary; the decoder loop terminates on it.
     */
    TokenId eos_token() const;

private:
    Model();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lattice

#endif  // LATTICE_MODEL_HPP
