/*
 * Perplexity sentinel. Loads a GGUF model and a TSV graph, reads a
 * text corpus from disk, and reports per-token perplexity under a
 * baseline (bias_strength=0) and under the configured bias. The
 * delta is the regression signal: biasing should not measurably
 * degrade fluency on prose unrelated to the graph.
 *
 * The substance lives in bench/perplexity.hpp + bench/score_sequence.hpp;
 * this file is the CLI driver.
 */

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "config.hpp"
#include "graph.hpp"
#include "model.hpp"
#include "perplexity.hpp"

using namespace lattice;

struct PplArgs {
    std::string  model_path;
    std::string  graph_path;
    std::string  corpus_path;

    /* Bias knobs. Defaults mirror LatticeConfig. */
    float        bias_strength    = 1.5f;
    float        bias_cap         = 4.0f;
    bool         completion_bias  = true;
    std::int32_t recency_window_k = 8;
};

static void PrintUsage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " --model <path> --graph <path> --corpus <path> [options]\n"
              << "Options:\n"
              << "  --model            <path>     Path to GGUF model (required)\n"
              << "  --graph            <path>     Path to graph TSV (required)\n"
              << "  --corpus           <path>     Plain-text corpus to score (required)\n"
              << "  --bias-strength    <float>    Additive logit shift; 0 = baseline (default: 1.5)\n"
              << "  --bias-cap         <float>    Per-target accumulation ceiling (default: 4.0)\n"
              << "  --completion-bias  <bool>     Bias remaining tokens of partial entities;\n"
              << "                                true|false (default: true)\n"
              << "  --recency-window   <int>      Recent-entity window size (default: 8)\n";
}

static bool ParseBool(const std::string& s, const std::string& flag) {
    if (s == "true"  || s == "1" || s == "on")  return true;
    if (s == "false" || s == "0" || s == "off") return false;
    std::cerr << "Invalid boolean value for " << flag << ": " << s << "\n";
    std::exit(1);
}

static PplArgs ParseArgs(int argc, char** argv) {
    PplArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            PrintUsage(argv[0]);
            std::exit(0);
        }
        if (i + 1 >= argc) {
            std::cerr << "Missing value for " << flag << "\n";
            PrintUsage(argv[0]);
            std::exit(1);
        }
        std::string val = argv[++i];
        if      (flag == "--model")            args.model_path       = val;
        else if (flag == "--graph")            args.graph_path       = val;
        else if (flag == "--corpus")           args.corpus_path      = val;
        else if (flag == "--bias-strength")    args.bias_strength    = std::stof(val);
        else if (flag == "--bias-cap")         args.bias_cap         = std::stof(val);
        else if (flag == "--completion-bias")  args.completion_bias  = ParseBool(val, flag);
        else if (flag == "--recency-window")   args.recency_window_k = std::stoi(val);
        else {
            std::cerr << "Unknown flag: " << flag << "\n";
            PrintUsage(argv[0]);
            std::exit(1);
        }
    }
    if (args.model_path.empty() || args.graph_path.empty() || args.corpus_path.empty()) {
        std::cerr << "Error: --model, --graph and --corpus are all required\n";
        PrintUsage(argv[0]);
        std::exit(1);
    }
    return args;
}

static std::string ReadFileWhole(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open())
        return {};
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char** argv) {
    const PplArgs args = ParseArgs(argc, argv);

    try {
        const std::string corpus = ReadFileWhole(args.corpus_path);
        if (corpus.empty()) {
            std::cerr << "Error: corpus file '" << args.corpus_path
                      << "' is missing or empty\n";
            return 1;
        }

        Model model = Model::load(args.model_path);
        Graph graph = Graph::load(args.graph_path);
        graph.bind_to_model(model);

        LatticeConfig baseline_cfg;
        baseline_cfg.bias_strength    = 0.0f;
        baseline_cfg.bias_cap         = args.bias_cap;
        baseline_cfg.completion_bias  = args.completion_bias;
        baseline_cfg.recency_window_k = static_cast<std::size_t>(args.recency_window_k);

        LatticeConfig lattice_cfg;
        lattice_cfg.bias_strength    = args.bias_strength;
        lattice_cfg.bias_cap         = args.bias_cap;
        lattice_cfg.completion_bias  = args.completion_bias;
        lattice_cfg.recency_window_k = static_cast<std::size_t>(args.recency_window_k);

        const double baseline_ppl = ComputePerplexity(model, graph, baseline_cfg, corpus);
        const double lattice_ppl  = ComputePerplexity(model, graph, lattice_cfg,  corpus);
        const auto abs_d = lattice_ppl - baseline_ppl;
        const auto rel_d = baseline_ppl > 0.0 ? 100.0 * abs_d / baseline_ppl : 0.0;

        char base_buf[16], latt_buf[16], abs_buf[16], rel_buf[16];
        std::snprintf(base_buf, sizeof(base_buf), "%9.4f",  baseline_ppl);
        std::snprintf(latt_buf, sizeof(latt_buf), "%9.4f",  lattice_ppl);
        std::snprintf(abs_buf,  sizeof(abs_buf),  "%+8.4f", abs_d);
        std::snprintf(rel_buf,  sizeof(rel_buf),  "%+6.2f%%", rel_d);

        std::cout << "Corpus: " << args.corpus_path
                  << " (" << corpus.size() << " bytes)\n"
                  << "  baseline ppl: " << base_buf << "\n"
                  << "  lattice  ppl: " << latt_buf
                  << " (delta " << abs_buf << ", " << rel_buf << ")\n\n"
                  << "bias: strength=" << args.bias_strength
                  << " cap="           << args.bias_cap
                  << " completion="    << (args.completion_bias ? "on" : "off")
                  << " recency_k="     << args.recency_window_k
                  << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
