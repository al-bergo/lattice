/*
 * Benchmark tool for the lattice inference engine. Runs multiple greedy
 * generations and reports statistics on prefill time and generation speed.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "arena.hpp"
#include "lattice.hpp"

using namespace lattice;
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

struct BenchArgs {
    std::string model_path;
    std::string prompt = "The quick brown fox jumps over the lazy dog.";
    int32_t n_tokens = 128;
    int32_t n_runs = 5;
    int32_t warmup = 1;
};

struct RunResult {
    double prefill_sec;
    double gen_sec;
    int32_t n_generated;
};

struct Stats {
    double mean;
    double median;
    double stddev;
    double min;
    double max;
};

/*
 * Compute basic descriptive statistics over a vector of samples.
 */
static Stats ComputeStats(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    Stats s{};
    s.min = samples.front();
    s.max = samples.back();
    s.median = samples[samples.size() / 2];

    double sum = 0.0;
    for (double v : samples) sum += v;
    s.mean = sum / samples.size();

    double sq_sum = 0.0;
    for (double v : samples) sq_sum += (v - s.mean) * (v - s.mean);
    s.stddev = std::sqrt(sq_sum / samples.size());

    return s;
}

/*
 * Run a single benchmark iteration: tokenize prompt, do prefill, then
 * generate n_tokens with greedy decoding. Returns timing breakdown.
 */
static RunResult RunOnce(Model& model, Arena& arena, const std::string& prompt, int32_t n_tokens) {
    arena.reset();
    const int n_vocab = model.vocab_size();

    // Tokenize prompt
    Span<TokenId> prompt_tokens = arena.alloc_span<TokenId>(2048);
    std::size_t n_prompt = model.tokenize(prompt, prompt_tokens, true);

    // Prefill: process all prompt tokens in one forward pass
    auto t0 = Clock::now();
    model.forward_pass({prompt_tokens.data(), n_prompt});
    auto t1 = Clock::now();

    // Generation loop: greedy sampling
    int32_t generated = 0;
    for (int32_t i = 0; i < n_tokens; ++i) {
        Span<const float> logits = model.get_logits();
        TokenId next = static_cast<TokenId>(
            std::max_element(logits.begin(), logits.end()) - logits.begin()
        );
        ++generated;
        model.forward_pass({&next, 1});
    }
    auto t2 = Clock::now();

    return {
        Seconds(t1 - t0).count(),
        Seconds(t2 - t1).count(),
        generated
    };
}

static void PrintUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " --model <path> [options]\n"
              << "Options:\n"
              << "  --model     <path>   Path to GGUF model (required)\n"
              << "  --prompt    <text>   Fixed prompt (default: pangram)\n"
              << "  --n-tokens  <int>    Tokens to generate per run (default: 128)\n"
              << "  --n-runs    <int>    Timed runs (default: 5)\n"
              << "  --warmup    <int>    Warmup runs (not counted, default: 1)\n";
}

static BenchArgs ParseArgs(int argc, char** argv) {
    BenchArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            PrintUsage(argv[0]);
            std::exit(0);
        }
        if (i + 1 >= argc) {
            std::cerr << "Missing value for " << flag << "\n";
            std::exit(1);
        }
        std::string val = argv[++i];
        if (flag == "--model")          args.model_path = val;
        else if (flag == "--prompt")    args.prompt = val;
        else if (flag == "--n-tokens")  args.n_tokens = std::stoi(val);
        else if (flag == "--n-runs")    args.n_runs = std::stoi(val);
        else if (flag == "--warmup")    args.warmup = std::stoi(val);
        else {
            std::cerr << "Unknown flag: " << flag << "\n";
            std::exit(1);
        }
    }
    if (args.model_path.empty()) {
        std::cerr << "Error: --model is required\n";
        std::exit(1);
    }
    return args;
}

static void PrintStats(const char* label, const Stats& s, const char* unit) {
    std::cout << std::fixed << std::setprecision(3)
              << "  " << std::left << std::setw(24) << label
              << " mean=" << s.mean
              << " median=" << s.median
              << " stddev=" << s.stddev
              << " min=" << s.min
              << " max=" << s.max
              << " " << unit << "\n";
}

int main(int argc, char** argv) {
    BenchArgs args = ParseArgs(argc, argv);

    try {
        std::cout << "Loading model: " << args.model_path << "\n";
        Model model = Model::load(args.model_path);
        Arena arena(16 * 1024 * 1024);

        // Warmup: prime caches, stabilize CPU frequency
        for (int32_t i = 0; i < args.warmup; ++i) {
            std::cout << "Warmup " << (i + 1) << "/" << args.warmup << "...\n";
            RunOnce(model, arena, args.prompt, args.n_tokens);
        }

        // Timed runs
        std::vector<RunResult> results;
        results.reserve(args.n_runs);
        for (int32_t i = 0; i < args.n_runs; ++i) {
            std::cout << "Run " << (i + 1) << "/" << args.n_runs << "...\n";
            results.push_back(RunOnce(model, arena, args.prompt, args.n_tokens));
        }

        // Aggregate statistics
        std::vector<double> prefill_ms, gen_tps;
        for (const RunResult& r : results) {
            prefill_ms.push_back(r.prefill_sec * 1000.0);
            gen_tps.push_back(r.n_generated / r.gen_sec);
        }

        std::cout << "\n--- Results (" << args.n_runs << " runs, "
                  << args.n_tokens << " tokens each) ---\n";
        PrintStats("Prefill time:", ComputeStats(prefill_ms), "ms");
        PrintStats("Generation speed:", ComputeStats(gen_tps), "tok/s");

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
