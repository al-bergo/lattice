#include <gtest/gtest.h>

#include "arena.hpp"

namespace lattice {
namespace {

TEST(ArenaTest, CreateAndDestroy) {
    Arena arena(4096);
    EXPECT_EQ(arena.capacity(), 4096);
    EXPECT_EQ(arena.used(), 0);
}

TEST(ArenaTest, AllocSingle) {
    Arena arena(4096);
    int* p = arena.alloc<int>();
    ASSERT_NE(p, nullptr);
    *p = 42;
    EXPECT_EQ(*p, 42);
    EXPECT_GT(arena.used(), 0);
}

TEST(ArenaTest, AllocMultiple) {
    Arena arena(4096);
    int* arr = arena.alloc<int>(10);
    ASSERT_NE(arr, nullptr);
    for (int i = 0; i < 10; ++i)
        arr[i] = i;
    for (int i = 0; i < 10; ++i)
        EXPECT_EQ(arr[i], i);
}

TEST(ArenaTest, AllocSpan) {
    Arena arena(4096);
    Span<float> span = arena.alloc_span<float>(5);
    EXPECT_EQ(span.size(), 5);
    EXPECT_NE(span.data(), nullptr);
}

TEST(ArenaTest, Reset) {
    Arena arena(4096);
    arena.alloc<int>(100);
    std::size_t used_before = arena.used();
    EXPECT_GT(used_before, 0);

    arena.reset();
    EXPECT_EQ(arena.used(), 0);
    EXPECT_EQ(arena.capacity(), 4096);
}

TEST(ArenaTest, AllocRespectAlignment) {
    Arena arena(4096);
    arena.alloc<char>(1);
    double* d = arena.alloc<double>();
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(d) % alignof(double), 0);
}

TEST(ArenaTest, ThrowsOnOutOfMemory) {
    Arena arena(64);
    EXPECT_THROW(arena.alloc<char>(128), std::runtime_error);
}

TEST(ArenaTest, MoveConstruct) {
    Arena arena1(4096);
    int* p = arena1.alloc<int>();
    *p = 123;

    Arena arena2(std::move(arena1));
    EXPECT_EQ(arena2.capacity(), 4096);
    EXPECT_GT(arena2.used(), 0);
}

TEST(ArenaTest, MoveAssign) {
    Arena arena1(4096);
    arena1.alloc<int>(10);

    Arena arena2(2048);
    arena2 = std::move(arena1);

    EXPECT_EQ(arena2.capacity(), 4096);
    EXPECT_GT(arena2.used(), 0);
}

TEST(ArenaTest, SequentialAllocsVaryingAlignment) {
    Arena arena(4096);

    char* c = arena.alloc<char>(3);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(c) % alignof(char), 0);

    int* i = arena.alloc<int>(2);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(i) % alignof(int), 0);

    double* d = arena.alloc<double>(1);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(d) % alignof(double), 0);

    char* c2 = arena.alloc<char>(1);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(c2) % alignof(char), 0);

    long double* ld = arena.alloc<long double>(1);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(ld) % alignof(long double), 0);
}

TEST(ArenaTest, AllocZeroSize) {
    Arena arena(4096);
    std::size_t used_before = arena.used();
    int* p = arena.alloc<int>(0);
    EXPECT_NE(p, nullptr);
    EXPECT_EQ(arena.used(), used_before);
}

}  // namespace
}  // namespace lattice
