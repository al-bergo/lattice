/*
 * Simple CLI for the lattice inference engine. Takes a model path, a graph
 * path, a prompt and sampling/bias params; prints the generated completion.
 */

#include <cstdlib>
#include <iostream>
#include <string>

#include "arena.hpp"
#include "config.hpp"
#include "decoder.hpp"
#include "graph.hpp"
#include "model.hpp"

using namespace lattice;

struct CliArgs {
    std::string model_path;
    std::string graph_path;
    std::string prompt              = "The capital of France is";
    float       temperature         = 0.0f;
    float       top_p               = 0.9f;
    std::uint64_t seed              = 42;
    std::int32_t  max_output_tokens = 64;

    /* Bias knobs. Defaults mirror LatticeConfig. */
    float        bias_strength      = 1.5f;
    float        bias_cap           = 4.0f;
    bool         completion_bias    = true;
    std::int32_t recency_window_k   = 8;
};

static void PrintUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " --model <path> --graph <path> [options]\n"
              << "Options:\n"
              << "  --model            <path>     Path to GGUF model (required)\n"
              << "  --graph            <path>     Path to graph TSV (required)\n"
              << "  --prompt           <text>     Prompt text (default: \"The capital of France is\")\n"
              << "  --temperature      <float>    Sampling temperature, 0 = greedy (default: 0.0)\n"
              << "  --top-p            <float>    Top-p nucleus threshold (default: 0.9)\n"
              << "  --seed             <uint>     RNG seed, 0 = random (default: 42)\n"
              << "  --max-tokens       <int>      Max output tokens (default: 64)\n"
              << "  --bias-strength    <float>    Additive logit shift per contribution; 0 = off (default: 1.5)\n"
              << "  --bias-cap         <float>    Per-target accumulation ceiling (default: 4.0)\n"
              << "  --completion-bias  <bool>     Bias remaining tokens of partial entities; true|false (default: true)\n"
              << "  --recency-window   <int>      Recent-entity window size (default: 8)\n";
}

/* Parse a string into a bool: accepts true/false, 1/0, on/off (case-sensitive). */
static bool ParseBool(const std::string& s, const std::string& flag) {
    if (s == "true"  || s == "1" || s == "on")  return true;
    if (s == "false" || s == "0" || s == "off") return false;
    std::cerr << "Invalid boolean value for " << flag << ": " << s << "\n";
    std::exit(1);
}

static CliArgs ParseArgs(int argc, char** argv) {
    CliArgs args;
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
        if (flag == "--model")                 args.model_path        = val;
        else if (flag == "--graph")            args.graph_path        = val;
        else if (flag == "--prompt")           args.prompt            = val;
        else if (flag == "--temperature")      args.temperature       = std::stof(val);
        else if (flag == "--top-p")            args.top_p             = std::stof(val);
        else if (flag == "--seed")             args.seed              = std::stoull(val);
        else if (flag == "--max-tokens")       args.max_output_tokens = std::stoi(val);
        else if (flag == "--bias-strength")    args.bias_strength     = std::stof(val);
        else if (flag == "--bias-cap")         args.bias_cap          = std::stof(val);
        else if (flag == "--completion-bias")  args.completion_bias   = ParseBool(val, flag);
        else if (flag == "--recency-window")   args.recency_window_k  = std::stoi(val);
        else {
            std::cerr << "Unknown flag: " << flag << "\n";
            PrintUsage(argv[0]);
            std::exit(1);
        }
    }
    if (args.model_path.empty()) {
        std::cerr << "Error: --model is required\n";
        PrintUsage(argv[0]);
        std::exit(1);
    }
    if (args.graph_path.empty()) {
        std::cerr << "Error: --graph is required\n";
        PrintUsage(argv[0]);
        std::exit(1);
    }
    return args;
}

int main(int argc, char** argv) {
    CliArgs args = ParseArgs(argc, argv);

    try {
        Model model = Model::load(args.model_path);
        Graph graph = Graph::load(args.graph_path);
        graph.bind_to_model(model);

        LatticeConfig cfg;
        cfg.gen_cfg.sampler.temperature = args.temperature;
        cfg.gen_cfg.sampler.top_p       = args.top_p;
        cfg.gen_cfg.sampler.seed        = args.seed;
        cfg.gen_cfg.max_output_tokens   = args.max_output_tokens;
        cfg.bias_strength               = args.bias_strength;
        cfg.bias_cap                    = args.bias_cap;
        cfg.completion_bias             = args.completion_bias;
        cfg.recency_window_k            = static_cast<std::size_t>(args.recency_window_k);

        Decoder<Model> decoder(model, graph, cfg);
        Arena arena(64 * 1024 * 1024);
        const auto out = decoder.generate(args.prompt, arena);

        std::cout << args.prompt
                  << model.detokenize({out.tokens.data(), out.tokens.size()})
                  << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
