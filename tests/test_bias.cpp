#include <gtest/gtest.h>

#include <bias.hpp>

namespace lattice {
namespace  {

TEST(RecencyWindowTest, EmptyOnConstruction) {
    const auto wdw = RecencyWindow(42U);

    EXPECT_EQ(0U, wdw.size());
    EXPECT_TRUE(wdw.view().empty());
}

TEST(RecencyWindowTest, PushBelowCapacity) {
    auto wdw = RecencyWindow(42U);

    wdw.push(1U);
    wdw.push(2U);
    wdw.push(3U);
    const auto wdw_view = wdw.view();
    ASSERT_EQ(3U, wdw.size());
    ASSERT_EQ(3U, wdw_view.size());

    std::size_t cnt = 1U;
    for (const auto elem : wdw_view) EXPECT_EQ(cnt++, elem);
}

TEST(RecencyWindowTest, PushAtCapacity) {
    auto wdw = RecencyWindow(3U);

    wdw.push(1U);
    wdw.push(2U);
    wdw.push(3U);

    EXPECT_EQ(3U, wdw.size());
}

TEST(RecencyWindowTest, PushOverwritesOldest) {
    auto wdw = RecencyWindow(3U);

    wdw.push(1U);
    wdw.push(2U);
    wdw.push(3U);
    wdw.push(4U);
    ASSERT_EQ(3U, wdw.size());

    const auto wdw_view = wdw.view();
    EXPECT_EQ(4U, *(wdw_view.begin() + 0));
    EXPECT_EQ(2U, *(wdw_view.begin() + 1));
    EXPECT_EQ(3U, *(wdw_view.begin() + 2));
}

TEST(RecencyWindowTest, ClearThenPush) {
    auto wdw = RecencyWindow(3U);

    wdw.push(1U);
    wdw.push(2U);
    ASSERT_TRUE(wdw.size() != 0U);
    wdw.clear();
    ASSERT_TRUE(wdw.view().empty());

    /* Buffer must remain usable: capacity is preserved across clear. */
    wdw.push(7U);
    ASSERT_EQ(1U, wdw.size());
    EXPECT_EQ(7U, *wdw.view().begin());
}

TEST(RecencyWindowTest, DuplicatesAllowed) {
    auto wdw = RecencyWindow(3U);

    wdw.push(1U);
    wdw.push(1U);
    
    for (const auto elem : wdw.view()) EXPECT_EQ(1U, elem);
}
    
}  // namespace
}  // lattice

