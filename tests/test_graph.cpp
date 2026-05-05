#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "graph.hpp"
#include "fakes.hpp"

namespace lattice {
namespace {

/*
 * Fixture that writes a small TSV to a temp file and cleans it up. The
 * triples form a canonical Paris/France/Europe/Eiffel_Tower example so
 * IDs and CSR layout are predictable and easy to reason about.
 */
class GraphTsvTest : public ::testing::Test {
protected:
    void SetUp() override {
        path_ = std::string(::testing::TempDir()) + "/lattice_test.tsv";
        std::ofstream out(path_);
        out << "Paris\tcapital_of\tFrance\n"
            << "France\tcontinent\tEurope\n"
            << "Eiffel_Tower\tlocated_in\tParis\n"
            << "Eiffel_Tower\tlocated_in\tFrance\n";
    }

    void TearDown() override {
        std::remove(path_.c_str());
    }

    std::string path_;
};

TEST_F(GraphTsvTest, LoadsCounts) {
    Graph g = Graph::load(path_);
    EXPECT_EQ(g.num_entities(), 4u);    // Paris, France, Europe, Eiffel_Tower
    EXPECT_EQ(g.num_relations(), 3u);   // capital_of, continent, located_in
    EXPECT_EQ(g.num_triples(), 4u);
}

TEST_F(GraphTsvTest, AssignsDenseIdsInFirstSightOrder) {
    Graph g = Graph::load(path_);
    // Entities are interned on first occurrence in the file.
    EXPECT_EQ(g.entity_id("Paris"),        0u);
    EXPECT_EQ(g.entity_id("France"),       1u);
    EXPECT_EQ(g.entity_id("Europe"),       2u);
    EXPECT_EQ(g.entity_id("Eiffel_Tower"), 3u);

    EXPECT_EQ(g.relation_id("capital_of"), 0u);
    EXPECT_EQ(g.relation_id("continent"),  1u);
    EXPECT_EQ(g.relation_id("located_in"), 2u);
}

TEST_F(GraphTsvTest, NameLookupRoundtrips) {
    Graph g = Graph::load(path_);
    const EntityId paris = g.entity_id("Paris");
    EXPECT_EQ(g.entity_name(paris), "Paris");

    const RelationId cap = g.relation_id("capital_of");
    EXPECT_EQ(g.relation_name(cap), "capital_of");
}

TEST_F(GraphTsvTest, UnknownNameThrows) {
    Graph g = Graph::load(path_);
    EXPECT_THROW(g.entity_id("Atlantis"), std::out_of_range);
    EXPECT_THROW(g.relation_id("sibling_of"), std::out_of_range);
}

TEST_F(GraphTsvTest, ForwardEdgesParisHasCapitalOfFrance) {
    Graph g = Graph::load(path_);
    const EntityId paris  = g.entity_id("Paris");
    const EntityId france = g.entity_id("France");
    const RelationId cap  = g.relation_id("capital_of");

    Span<const Edge> edges = g.forward_edges(paris);
    ASSERT_EQ(edges.size(), 1u);
    EXPECT_EQ(edges[0].relation, cap);
    EXPECT_EQ(edges[0].tail, france);
}

TEST_F(GraphTsvTest, ForwardEdgesEuropeIsLeaf) {
    Graph g = Graph::load(path_);
    const EntityId europe = g.entity_id("Europe");
    Span<const Edge> edges = g.forward_edges(europe);
    EXPECT_TRUE(edges.empty());
}

TEST_F(GraphTsvTest, ForwardEdgesEiffelTowerHasTwo) {
    Graph g = Graph::load(path_);
    const EntityId eiffel = g.entity_id("Eiffel_Tower");
    const EntityId paris  = g.entity_id("Paris");
    const EntityId france = g.entity_id("France");
    const RelationId loc  = g.relation_id("located_in");

    Span<const Edge> edges = g.forward_edges(eiffel);
    ASSERT_EQ(edges.size(), 2u);

    // Both edges share the same relation; tails are Paris and France in
    // input order (std::sort by head is not required to be stable, but
    // with a single key all equal-head triples keep their relative
    // order in practice; we check set membership to be safe).
    EXPECT_EQ(edges[0].relation, loc);
    EXPECT_EQ(edges[1].relation, loc);
    const bool has_paris  = edges[0].tail == paris  || edges[1].tail == paris;
    const bool has_france = edges[0].tail == france || edges[1].tail == france;
    EXPECT_TRUE(has_paris);
    EXPECT_TRUE(has_france);
}

TEST_F(GraphTsvTest, ForwardEdgesByRelationFindsOne) {
    Graph g = Graph::load(path_);
    const EntityId paris  = g.entity_id("Paris");
    const EntityId france = g.entity_id("France");
    const RelationId cap  = g.relation_id("capital_of");

    Span<const Edge> edges = g.forward_edges(paris, cap);
    ASSERT_EQ(edges.size(), 1u);

    EXPECT_EQ(edges[0].tail, france);
}

TEST_F(GraphTsvTest, ForwardEdgesByRelationFindsMany) {
    Graph g = Graph::load(path_);
    const EntityId eiffel = g.entity_id("Eiffel_Tower");
    const EntityId paris  = g.entity_id("Paris");
    const EntityId france = g.entity_id("France");
    const RelationId loc  = g.relation_id("located_in");

    Span<const Edge> edges = g.forward_edges(eiffel, loc);
    ASSERT_EQ(edges.size(), 2u);

    // Tail order within a single relation is unspecified; check membership.
    const bool has_paris  = edges[0].tail == paris  || edges[1].tail == paris;
    const bool has_france = edges[0].tail == france || edges[1].tail == france;
    EXPECT_TRUE(has_paris);
    EXPECT_TRUE(has_france);
}

TEST_F(GraphTsvTest, ForwardEdgesByRelationEmptyForUnknownRelation) {
    // Paris has one outgoing edge (capital_of)
    Graph g = Graph::load(path_);
    const EntityId paris = g.entity_id("Paris");
    const RelationId cnt = g.relation_id("continent");

    Span<const Edge> edges = g.forward_edges(paris, cnt);
    EXPECT_TRUE(edges.empty());
}

TEST_F(GraphTsvTest, ForwardEdgesByRelationEmptyForLeafEntity) {
    // Europe has zero outgoing edges
    Graph g = Graph::load(path_);
    const EntityId europe = g.entity_id("Europe");
    const RelationId cap  = g.relation_id("capital_of");

    Span<const Edge> edges = g.forward_edges(europe, cap);
    EXPECT_TRUE(edges.empty());
}

TEST_F(GraphTsvTest, ForwardEdgesReturnsRelationSorted) {
    // Verifies post-load invariant: each head's slice is sorted by relation.
    Graph g = Graph::load(path_);
    for (EntityId h = 0; h < g.num_entities(); ++h) {
        Span<const Edge> edges = g.forward_edges(h);
        for (std::size_t i = 1; i < edges.size(); ++i)
            EXPECT_LE(edges[i - 1].relation, edges[i].relation)
                << "head=" << h << " i=" << i;
    }
}

TEST(GraphTest, ThrowsOnMissingFile) {
    EXPECT_THROW(Graph::load("/nonexistent/path.tsv"), std::runtime_error);
}

TEST(GraphTest, ThrowsOnMalformedLine) {
    const std::string path = std::string(::testing::TempDir()) + "/lattice_test_bad.tsv";
    {
        std::ofstream out(path);
        out << "Paris\tcapital_of\tFrance\n"
            << "only_two_fields\there\n";
    }
    EXPECT_THROW(Graph::load(path), std::runtime_error);
    std::remove(path.c_str());
}

TEST(GraphTest, ThrowsOnEmptyHead) {
    const std::string path = std::string(::testing::TempDir()) + "/lattice_test_empty_head.tsv";
    {
        std::ofstream out(path);
        out << "Paris\tcapital_of\tFrance\n"
            << "\tcontinent\tEurope\n";
    }
    EXPECT_THROW(Graph::load(path), std::runtime_error);
    std::remove(path.c_str());
}

TEST(GraphTest, ThrowsOnEmptyRelation) {
    const std::string path = std::string(::testing::TempDir()) + "/lattice_test_empty_relation.tsv";
    {
        std::ofstream out(path);
        out << "Paris\t\tFrance\n";
    }
    EXPECT_THROW(Graph::load(path), std::runtime_error);
    std::remove(path.c_str());
}

/* --- Aho-Corasick --- */

/*
 * Build a TokenIndex from a list of per-entity token sequences. Mirrors
 * the CSR layout that bind_to_model would produce, but without a real
 * tokenizer in the loop.
 */
TokenIndex MakeTokenIndex(const std::vector<std::vector<TokenId>>& patterns) {
    TokenIndex idx;
    idx.offsets.push_back(0);
    for (const auto& p : patterns) {
        idx.token_data.insert(idx.token_data.end(), p.begin(), p.end());
        idx.offsets.push_back(static_cast<std::uint32_t>(idx.token_data.size()));
    }
    return idx;
}

TEST(AhoCorasickTest, EmptyIndexHasOnlyRoot) {
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({}));
    EXPECT_EQ(ac.initial_state(), 0u);
    EXPECT_TRUE(ac.matches_at(0).empty());
}

TEST(AhoCorasickTest, SinglePatternExactMatch) {
    // entity 0 = [10, 20, 30]
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({{10, 20, 30}}));

    StateId s0 = ac.initial_state();
    StateId s1 = ac.step(s0, 10);
    StateId s2 = ac.step(s1, 20);
    StateId s3 = ac.step(s2, 30);

    EXPECT_TRUE(ac.matches_at(s0).empty());
    EXPECT_TRUE(ac.matches_at(s1).empty());
    EXPECT_TRUE(ac.matches_at(s2).empty());

    Span<const EntityId> matches = ac.matches_at(s3);
    ASSERT_EQ(matches.size(), 1u);
    EXPECT_EQ(matches[0], 0u);
}

TEST(AhoCorasickTest, TwoDisjointPatterns) {
    // entity 0 = [10, 20]; entity 1 = [30, 40]
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({{10, 20}, {30, 40}}));

    StateId s_a = ac.step(ac.step(ac.initial_state(), 10), 20);
    StateId s_b = ac.step(ac.step(ac.initial_state(), 30), 40);

    auto m_a = ac.matches_at(s_a);
    ASSERT_EQ(m_a.size(), 1u);
    EXPECT_EQ(m_a[0], 0u);

    auto m_b = ac.matches_at(s_b);
    ASSERT_EQ(m_b.size(), 1u);
    EXPECT_EQ(m_b[0], 1u);
}

TEST(AhoCorasickTest, SuffixPrefixOverlapTransitsViaFailureLink) {
    // entity 0 = [1, 2, 3]; entity 1 = [2, 3, 4].
    // After walking [1, 2, 3], stepping on 4 should follow the failure
    // link to state [2, 3] (longest proper suffix that is a prefix of
    // pattern 1) and arrive at the terminal of pattern 1.
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({{1, 2, 3}, {2, 3, 4}}));

    StateId s = ac.initial_state();
    s = ac.step(s, 1);
    s = ac.step(s, 2);
    s = ac.step(s, 3);
    auto m1 = ac.matches_at(s);
    ASSERT_EQ(m1.size(), 1u);
    EXPECT_EQ(m1[0], 0u);

    s = ac.step(s, 4);
    auto m2 = ac.matches_at(s);
    ASSERT_EQ(m2.size(), 1u);
    EXPECT_EQ(m2[0], 1u);
}

TEST(AhoCorasickTest, InheritedMatchesViaFailureLink) {
    // entity 0 = [100, 200]; entity 1 = [200].
    // At the [100, 200] terminal, the failure link points to the [200]
    // terminal, so matches_at must report both entity 0 and entity 1.
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({{100, 200}, {200}}));

    StateId s = ac.initial_state();
    s = ac.step(s, 100);
    s = ac.step(s, 200);

    auto matches = ac.matches_at(s);
    ASSERT_EQ(matches.size(), 2u);
    std::vector<EntityId> got(matches.begin(), matches.end());
    std::sort(got.begin(), got.end());
    EXPECT_EQ(got[0], 0u);
    EXPECT_EQ(got[1], 1u);
}

TEST(AhoCorasickTest, GotoEdgesSortedRegardlessOfInsertionOrder) {
    // Three patterns share the [5] prefix; their second tokens (1, 9, 3)
    // are inserted out of order. step relies on the sorted-by-token
    // invariant for its early-break (tr.token > token), so an
    // insertion-order layout would miss matches.
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({
        {5, 1},
        {5, 9},
        {5, 3},
    }));

    StateId s5 = ac.step(ac.initial_state(), 5);

    StateId s1 = ac.step(s5, 1);
    auto m1 = ac.matches_at(s1);
    ASSERT_EQ(m1.size(), 1u);
    EXPECT_EQ(m1[0], 0u);

    StateId s9 = ac.step(s5, 9);
    auto m9 = ac.matches_at(s9);
    ASSERT_EQ(m9.size(), 1u);
    EXPECT_EQ(m9[0], 1u);

    // Load-bearing assertion: with insertion-order layout [1, 9, 3], the
    // early-break (9 > 3) would fire before reaching 3.
    StateId s3 = ac.step(s5, 3);
    auto m3 = ac.matches_at(s3);
    ASSERT_EQ(m3.size(), 1u);
    EXPECT_EQ(m3[0], 2u);
}

TEST(AhoCorasickTest, GotoMissAtRootReturnsRoot) {
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({{10}}));
    StateId s = ac.step(ac.initial_state(), 999);
    EXPECT_EQ(s, 0u);
    EXPECT_TRUE(ac.matches_at(s).empty());
}

TEST(AhoCorasickTest, GotoMissOnIntermediateWalksFailToRoot) {
    // Pattern [10, 20]. From state [10], stepping on 999 has no goto and
    // [10]'s failure link is root, which also has no goto on 999.
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({{10, 20}}));

    StateId s = ac.step(ac.initial_state(), 10);
    s = ac.step(s, 999);
    EXPECT_EQ(s, 0u);
}

TEST(AhoCorasickTest, OutgoingFromRootEnumeratesAllInitialTokens) {
    // Three patterns starting with distinct tokens: root must expose
    // exactly one transition per pattern, on each pattern's first token.
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({
        {10, 20},
        {30},
        {40, 50, 60},
    }));

    Span<const Transition> out = ac.outgoing_at(ac.initial_state());
    ASSERT_EQ(out.size(), 3u);

    std::vector<TokenId> tokens;
    for (const Transition& t : out) tokens.push_back(t.token);
    std::sort(tokens.begin(), tokens.end());
    EXPECT_EQ(tokens[0], 10);
    EXPECT_EQ(tokens[1], 30);
    EXPECT_EQ(tokens[2], 40);
}

TEST(AhoCorasickTest, OutgoingFromTerminalCanBeEmpty) {
    // Pattern [10, 20]: the [10, 20] terminal has no children in the
    // trie, so its outgoing slice is empty.
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({{10, 20}}));

    StateId terminal = ac.step(ac.step(ac.initial_state(), 10), 20);
    EXPECT_TRUE(ac.outgoing_at(terminal).empty());
}

TEST(AhoCorasickTest, OutgoingSortedByToken) {
    // Three patterns share the [5] prefix; their continuations (1, 9, 3)
    // are inserted out of order. outgoing_at must report them sorted by
    // token (CSR layout invariant relied on by step's early-break).
    AhoCorasick ac = AhoCorasick::build(MakeTokenIndex({
        {5, 1},
        {5, 9},
        {5, 3},
    }));

    StateId s5 = ac.step(ac.initial_state(), 5);
    Span<const Transition> out = ac.outgoing_at(s5);
    ASSERT_EQ(out.size(), 3u);
    EXPECT_EQ(out[0].token, 1);
    EXPECT_EQ(out[1].token, 3);
    EXPECT_EQ(out[2].token, 9);
}

/* --- bind_to_model --- */

TEST_F(GraphTsvTest, BindToModelPopulatesTokenIndex) {
    FakeTokenizer fake;
    fake.table["Paris"]        = {1, 2};
    fake.table["France"]       = {3, 4};
    fake.table["Europe"]       = {5};
    fake.table["Eiffel_Tower"] = {6, 7, 8, 9};

    Graph g = Graph::load(path_);
    g.bind_to_model(fake);

    auto check = [&](const std::string& name,
                     const std::vector<TokenId>& expected) {
        Span<const TokenId> got = g.entity_tokens(g.entity_id(name));
        ASSERT_EQ(got.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_EQ(got[i], expected[i]) << "mismatch at " << name << "[" << i << "]";
    };
    check("Paris",        {1, 2});
    check("France",       {3, 4});
    check("Europe",       {5});
    check("Eiffel_Tower", {6, 7, 8, 9});
}

TEST_F(GraphTsvTest, BindToModelBuildsAutomatonOverEntities) {
    FakeTokenizer fake;
    fake.table["Paris"]        = {1, 2};
    fake.table["France"]       = {3, 4};
    fake.table["Europe"]       = {5};
    fake.table["Eiffel_Tower"] = {6, 7, 8, 9};

    Graph g = Graph::load(path_);
    g.bind_to_model(fake);

    const AhoCorasick& ac = g.automaton();

    // Walking Paris's token sequence reaches a state whose match list
    // contains the Paris entity ID.
    StateId s = ac.step(ac.step(ac.initial_state(), 1), 2);
    auto m_paris = ac.matches_at(s);
    ASSERT_EQ(m_paris.size(), 1u);
    EXPECT_EQ(m_paris[0], g.entity_id("Paris"));

    // Single-token entity: Europe.
    s = ac.step(ac.initial_state(), 5);
    auto m_europe = ac.matches_at(s);
    ASSERT_EQ(m_europe.size(), 1u);
    EXPECT_EQ(m_europe[0], g.entity_id("Europe"));

    // A token absent from every entity returns to root.
    s = ac.step(ac.initial_state(), 999);
    EXPECT_EQ(s, ac.initial_state());
}

}  // namespace
}  // namespace lattice
