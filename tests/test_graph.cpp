#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>

#include "graph.hpp"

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

}  // namespace
}  // namespace lattice
