/*
 * Cloze-probe evaluation harness. Loads a GGUF model and a TSV graph,
 * synthesizes one cloze probe per triple, and runs each probe through
 * three columns (baseline / lattice / oracle), reporting aggregate
 * scoring metrics. Optional per-probe TSV dump for offline analysis.
 *
 * The library substance lives in bench/cloze.hpp and bench/score_*.hpp;
 * this file is the CLI driver.
 */

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "cloze.hpp"
#include "config.hpp"
#include "graph.hpp"
#include "model.hpp"
#include "score_sequence.hpp"
#include "score_util.hpp"
#include "span.hpp"

using namespace lattice;
using Clock   = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

struct EvalArgs {
    std::string  model_path;
    std::string  graph_path;
    std::string  out_tsv_path;
    std::size_t  top_n               = 5U;
    std::size_t  max_probes          = 0U;     // 0 = run all probes

    /* Bias knobs. Defaults mirror LatticeConfig. */
    float        bias_strength       = 1.5f;
    float        bias_cap            = 4.0f;
    bool         completion_bias     = true;
    std::int32_t recency_window_k    = 8;
};

/*
 * Running totals for one column over the probe set. Each probe folds
 * its scoring outputs into the totals.
 */
struct ColumnAggregate {
    std::string  name;
    std::size_t  probes              = 0;  // ticks once per probe
    std::size_t  total_positions     = 0;
    std::size_t  total_top1_correct  = 0;
    std::size_t  total_topN_correct  = 0;

    /* Answer-wise complement to (token-wise) total_top1_correct: counts
     * probes where every answer position landed the gold token as top-1.
     * The two can diverge — a model can stay strong on average tokens
     * yet never match a full answer end-to-end. Under teacher forcing
     * this is also a ceiling on autoregressive greedy decoding, which
     * can only do worse once an early miss taints its own context. */
    std::size_t  all_top1_probes     = 0;

    std::size_t  total_biased_steps  = 0;
    double       total_log_prob_sum  = 0.0;
    double       total_seconds       = 0.0;

    /* Synthetic columns (e.g. oracle) bypass the model and the bias
     * machinery, so log-prob and activation rate carry no signal and
     * are rendered as "n/a" instead of an underflowed 0. */
    bool         synthetic           = false;
};

static void PrintUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " --model <path> --graph <path> [options]\n"
              << "Options:\n"
              << "  --model            <path>     Path to GGUF model (required)\n"
              << "  --graph            <path>     Path to graph TSV (required)\n"
              << "  --out-tsv          <path>     Optional TSV destination for per-probe rows\n"
              << "  --top-n            <int>      N for top-N accuracy (default: 5)\n"
              << "  --max-probes       <int>      Cap probe count for quick iteration; 0 = all (default: 0)\n"
              << "  --bias-strength    <float>    Additive logit shift; 0 = baseline (default: 1.5)\n"
              << "  --bias-cap         <float>    Per-target accumulation ceiling (default: 4.0)\n"
              << "  --completion-bias  <bool>     Bias remaining tokens of partial entities;\n"
              << "                                true|false (default: true)\n"
              << "  --recency-window   <int>      Recent-entity window size (default: 8)\n";
}

/* Parse a string into a bool: accepts true/false, 1/0, on/off (case-sensitive). */
static bool ParseBool(const std::string& s, const std::string& flag) {
    if (s == "true"  || s == "1" || s == "on")  return true;
    if (s == "false" || s == "0" || s == "off") return false;
    std::cerr << "Invalid boolean value for " << flag << ": " << s << "\n";
    std::exit(1);
}

static EvalArgs ParseArgs(int argc, char** argv) {
    EvalArgs args;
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
        if      (flag == "--model")            args.model_path           = val;
        else if (flag == "--graph")            args.graph_path           = val;
        else if (flag == "--out-tsv")          args.out_tsv_path         = val;
        else if (flag == "--top-n")            args.top_n                = std::stoull(val);
        else if (flag == "--max-probes")       args.max_probes           = std::stoull(val);
        else if (flag == "--bias-strength")    args.bias_strength        = std::stof(val);
        else if (flag == "--bias-cap")         args.bias_cap             = std::stof(val);
        else if (flag == "--completion-bias")  args.completion_bias      = ParseBool(val, flag);
        else if (flag == "--recency-window")   args.recency_window_k     = std::stoi(val);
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

/* Per-probe scoring output: teacher-forced metrics + wall-clock latency. */
struct ProbeRunResult {
    SequenceMetrics metrics;
    double          seconds;
};

/* Run one teacher-forced scoring pass and time it. */
template <typename ModelType>
static ProbeRunResult ScoreOne(ModelType& model,
                               const Graph& graph,
                               const LatticeConfig& cfg,
                               const ClozeProbe& probe,
                               std::size_t top_n) {
    const auto t0 = Clock::now();
    const SequenceMetrics m = ScoreProbe(model, graph, cfg, probe, top_n);
    const auto t1 = Clock::now();
    return {m, Seconds(t1 - t0).count()};
}

static void FoldIntoColumn(const ProbeRunResult& r, ColumnAggregate& out) {
    ++out.probes;
    out.total_positions    += r.metrics.positions;
    out.total_top1_correct += r.metrics.top1_correct;
    out.total_topN_correct += r.metrics.topN_correct;
    out.total_biased_steps += r.metrics.biased_steps;
    out.total_log_prob_sum += r.metrics.log_prob_sum;
    if (r.metrics.positions > 0 && r.metrics.top1_correct == r.metrics.positions)
        ++out.all_top1_probes;
    out.total_seconds += r.seconds;
}

/*
 * Sanity check on the scoring pipeline: at each answer position, build
 * a logit vector that makes the gold token the strict argmax and feed
 * it through the top-k predicates. Both top-1 and top-N must come back
 * at 100% by construction; any deviation flags a regression in the
 * scoring primitives. The model is never invoked.
 */
static ColumnAggregate ScoreOracleColumn(const std::vector<ClozeProbe>& probes,
                                         std::int32_t vocab_size,
                                         std::size_t top_n) {
    ColumnAggregate out;
    out.name      = "oracle";
    out.synthetic = true;

    std::vector<float> logits(static_cast<std::size_t>(vocab_size), 0.0f);
    Span<const float>  view{logits.data(), logits.size()};

    for (const ClozeProbe& probe : probes) {
        const auto t0 = Clock::now();
        std::size_t local_top1 = 0, local_topN = 0;
        for (TokenId tok : probe.answer) {
            logits[tok] = 1.0f;
            if (IsTokenTop1(view, tok))         ++local_top1;
            if (IsTokenTopN(view, tok, top_n))  ++local_topN;
            logits[tok] = 0.0f;
        }
        const auto t1 = Clock::now();

        ++out.probes;
        out.total_positions    += probe.answer.size();
        out.total_top1_correct += local_top1;
        out.total_topN_correct += local_topN;
        if (!probe.answer.empty() && local_top1 == probe.answer.size())
            ++out.all_top1_probes;
        out.total_seconds += Seconds(t1 - t0).count();
    }
    return out;
}

/* Percentage formatter: a / b as XX.X%, with 0/0 rendered as "n/a". */
static std::string Pct(std::size_t a, std::size_t b) {
    if (b == 0)
        return "n/a";
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%5.1f%%",
                  100.0 * static_cast<double>(a) / static_cast<double>(b));
    return buf;
}

static void PrintSummary(const std::vector<ColumnAggregate>& cols,
                         std::size_t top_n) {
    std::cout << "\n=== Cloze probe evaluation ===\n";
    std::cout << std::left
              << std::setw(10) << "column"
              << std::setw(10) << "top-1"
              << std::setw(10) << ("top-" + std::to_string(top_n))
              << std::setw(10) << "all-top1"
              << std::setw(10) << "act.rate"
              << std::setw(12) << "ms/probe"
              << std::setw(14) << "mean log P"
              << "\n";
    for (const ColumnAggregate& c : cols) {
        const double mean_ms = c.probes > 0
            ? 1000.0 * c.total_seconds / static_cast<double>(c.probes)
            : 0.0;

        char ms_buf[16];
        std::snprintf(ms_buf, sizeof(ms_buf), "%8.2f", mean_ms);

        std::string act_str, log_str;
        if (c.synthetic) {
            act_str = "n/a";
            log_str = "n/a";
        } else {
            const double mean_log_p = c.total_positions > 0
                ? c.total_log_prob_sum / static_cast<double>(c.total_positions)
                : 0.0;
            char log_buf[16];
            std::snprintf(log_buf, sizeof(log_buf), "%8.4f", mean_log_p);
            act_str = Pct(c.total_biased_steps, c.total_positions);
            log_str = log_buf;
        }

        std::cout << std::left
                  << std::setw(10) << c.name
                  << std::setw(10) << Pct(c.total_top1_correct,  c.total_positions)
                  << std::setw(10) << Pct(c.total_topN_correct,  c.total_positions)
                  << std::setw(10) << Pct(c.all_top1_probes, c.probes)
                  << std::setw(10) << act_str
                  << std::setw(12) << ms_buf
                  << std::setw(14) << log_str
                  << "\n";
    }
}

/*
 * Build a LatticeConfig from args with the given bias strength.
 */
static LatticeConfig MakeConfig(const EvalArgs& args, float bias_strength) {
    LatticeConfig cfg;
    cfg.bias_strength    = bias_strength;
    cfg.bias_cap         = args.bias_cap;
    cfg.completion_bias  = args.completion_bias;
    cfg.recency_window_k = static_cast<std::size_t>(args.recency_window_k);
    return cfg;
}

/*
 * Fixed-width column layout for the per-probe TSV. The widths are
 * shared between the header writer and the row writer so the two
 * stay in sync. Overlong fields (rare for FB15k-237) overflow and
 * misalign their own row only — alignment resumes on the next row.
 */
constexpr int W_PID  = 8;
constexpr int W_COL  = 10;
constexpr int W_ENT  = 28;
constexpr int W_REL  = 28;
constexpr int W_POS  = 11;
constexpr int W_CNT  = 14;
constexpr int W_LOGP = 14;
constexpr int W_LAT  = 12;

/*
 * Open the per-probe TSV destination and write its header row.
 * No-op when path is empty (--out-tsv was not passed). Throws if the
 * file cannot be opened.
 */
static void OpenProbeTsv(std::ofstream& tsv, const std::string& path) {
    if (path.empty())
        return;
    tsv.open(path);
    if (!tsv.is_open())
        throw std::runtime_error("cannot open --out-tsv '" + path + "'");
    tsv << std::left
        << std::setw(W_PID)  << "probe_id"
        << std::setw(W_COL)  << "column"
        << std::setw(W_ENT)  << "head"
        << std::setw(W_REL)  << "relation"
        << std::setw(W_ENT)  << "tail"
        << std::setw(W_POS)  << "positions"
        << std::setw(W_CNT)  << "top1_correct"
        << std::setw(W_CNT)  << "topN_correct"
        << std::setw(W_CNT)  << "biased_steps"
        << std::setw(W_LOGP) << "log_prob_sum"
        << std::setw(W_LAT)  << "latency_us"
        << '\n';
}

/*
 * Write one TSV row describing a probe's run in a given column.
 * No-op when the stream is not open.
 */
static void WriteProbeRow(std::ofstream& tsv, std::size_t pid,
                          const char* column, const Graph& graph,
                          const ClozeProbe& probe, const ProbeRunResult& r) {
    if (!tsv.is_open())
        return;
    char log_buf[24];
    std::snprintf(log_buf, sizeof(log_buf), "%.6g", r.metrics.log_prob_sum);
    tsv << std::left
        << std::setw(W_PID)  << pid
        << std::setw(W_COL)  << column
        << std::setw(W_ENT)  << graph.entity_name(probe.head)
        << std::setw(W_REL)  << graph.relation_name(probe.relation)
        << std::setw(W_ENT)  << graph.entity_name(probe.tail)
        << std::setw(W_POS)  << r.metrics.positions
        << std::setw(W_CNT)  << r.metrics.top1_correct
        << std::setw(W_CNT)  << r.metrics.topN_correct
        << std::setw(W_CNT)  << r.metrics.biased_steps
        << std::setw(W_LOGP) << log_buf
        << std::setw(W_LAT)  << static_cast<long long>(r.seconds * 1e6)
        << '\n';
}

int main(int argc, char** argv) {
    const EvalArgs args = ParseArgs(argc, argv);

    try {
        const LatticeConfig baseline_cfg = MakeConfig(args, 0.0f);
        const LatticeConfig lattice_cfg  = MakeConfig(args, args.bias_strength);

        ColumnAggregate baseline{"baseline"};
        ColumnAggregate lattice {"lattice"};

        Model model = Model::load(args.model_path);
        Graph graph = Graph::load(args.graph_path);
        graph.bind_to_model(model);

        std::vector<ClozeProbe> probes = GenerateClozeProbes(graph, model);
        const auto total_probes = probes.size();
        if (args.max_probes > 0U && args.max_probes < probes.size())
            probes.resize(args.max_probes);

        std::cout << "Loaded " << probes.size() << " probes";
        if (probes.size() < total_probes)
            std::cout << " (capped from " << total_probes << " by --max-probes)";
        std::cout << " from " << graph.num_triples()  << " triples ("
                  << graph.num_entities() << " entities, "
                  << graph.num_relations() << " relations).\n";

        std::ofstream tsv;
        OpenProbeTsv(tsv, args.out_tsv_path);

        /* Score each probe under both bias configurations, fold the
         * results into their column aggregates, and (when --out-tsv
         * was set) dump one TSV row per (probe, column) pair. */
        for (std::size_t pid = 0; pid < probes.size(); ++pid) {
            const ClozeProbe& probe = probes[pid];

            const auto baseline_result =
                ScoreOne(model, graph, baseline_cfg, probe, args.top_n);
            FoldIntoColumn(baseline_result, baseline);
            WriteProbeRow(tsv, pid, "baseline", graph, probe, baseline_result);

            const auto lattice_result =
                ScoreOne(model, graph, lattice_cfg, probe, args.top_n);
            FoldIntoColumn(lattice_result, lattice);
            WriteProbeRow(tsv, pid, "lattice", graph, probe, lattice_result);
        }

        /* Oracle column: synthetic pass that must score 100% by
         * construction; any deviation flags a regression in the
         * scoring primitives themselves. */
        const ColumnAggregate oracle =
            ScoreOracleColumn(probes, model.vocab_size(), args.top_n);

        PrintSummary({baseline, lattice, oracle}, args.top_n);

        std::cout << "\nbias: strength=" << args.bias_strength
                  << " cap="             << args.bias_cap
                  << " completion="      << (args.completion_bias ? "on" : "off")
                  << " recency_k="       << args.recency_window_k
                  << "\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
