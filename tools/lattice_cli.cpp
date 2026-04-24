/*
 * Simple CLI for the lattice inference engine. Takes a model path, a prompt
 * and sampling params, prints the generated completion.
 */

#include <cstdlib>
#include <iostream>
#include <string>

#include "arena.hpp"
#include "lattice.hpp"

using namespace lattice;

struct CliArgs {
    std::string model_path;
    std::string prompt = "The capital of France is";
    float temperature = 0.0f;
    float top_p = 0.9f;
    uint64_t seed = 42;
    int32_t max_output_tokens = 64;
};

static void PrintUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " --model <path> [options]\n"
              << "Options:\n"
              << "  --model       <path>    Path to GGUF model (required)\n"
              << "  --prompt      <text>    Prompt text (default: \"The capital of France is\")\n"
              << "  --temperature <float>   Sampling temperature, 0 = greedy (default: 0.0)\n"
              << "  --top-p       <float>   Top-p nucleus threshold (default: 0.9)\n"
              << "  --seed        <uint>    RNG seed (default: 42)\n"
              << "  --max-tokens  <int>     Max output tokens (default: 64)\n";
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
        if (flag == "--model")             args.model_path = val;
        else if (flag == "--prompt")       args.prompt = val;
        else if (flag == "--temperature")  args.temperature = std::stof(val);
        else if (flag == "--top-p")        args.top_p = std::stof(val);
        else if (flag == "--seed")         args.seed = std::stoull(val);
        else if (flag == "--max-tokens")   args.max_output_tokens = std::stoi(val);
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
    return args;
}

int main(int argc, char** argv) {
    CliArgs args = ParseArgs(argc, argv);

    try {
        Model model = Model::load(args.model_path);

        GenerateConfig gen_config;
        gen_config.max_output_tokens = args.max_output_tokens;
        gen_config.sampler.temperature = args.temperature;
        gen_config.sampler.top_p = args.top_p;
        gen_config.sampler.seed = args.seed;

        // 16 MB arena: plenty for sampling scratch buffers
        Arena arena(16 * 1024 * 1024);

        std::cout << args.prompt << std::flush;

        std::vector<TokenId> output = model.generate(args.prompt, arena, gen_config);
        std::string text = model.detokenize({output.data(), output.size()});

        std::cout << text << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
