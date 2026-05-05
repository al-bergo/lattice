#ifndef LATTICE_CONFIG_HPP
#define LATTICE_CONFIG_HPP

#include <cstddef>
#include <cstdint>

namespace lattice {

/*
 * All user-facing configuration knobs live here. Each Config is an
 * aggregate type. Higher-level configs embed lower-level ones rather
 * than duplicating fields.
 */

/* Model loading knobs. */
struct ModelConfig {
    int32_t n_ctx = 2048;  // context window size
};

/* Sampler knobs. Used by both the baseline and graph-conditioned
 * decode loops. */
struct SamplerConfig {
    float    temperature = 1.0f;  // 0 = greedy (argmax)
    float    top_p       = 0.9f;  // nucleus sampling threshold
    uint64_t seed        = 0;     // 0 = use random seed
};

/* Per-call decode parameters: token budgets plus sampler config. */
struct GenerateConfig {
    int32_t       max_prompt_tokens = 1024;
    int32_t       max_output_tokens = 256;
    SamplerConfig sampler;
};

/* Engine-level knobs for the graph-conditioned decoder. Embeds a
 * GenerateConfig for the budget/sampler half. */
struct LatticeConfig {
    GenerateConfig gen_cfg;
    std::size_t    recency_window_k = 8;     // how many recent entities to track
    float          bias_strength    = 1.5f;  // additive logit shift per contribution
    float          bias_cap         = 4.0f;  // per-target accumulation ceiling
    bool           completion_bias  = true;  // bias remaining tokens of partial entities
};

}  // namespace lattice

#endif  // LATTICE_CONFIG_HPP
