include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)
FetchContent_MakeAvailable(googletest)

add_executable(lattice_tests
    test_arena.cpp
    test_graph.cpp
    test_bias.cpp
    test_decoder.cpp
    test_cloze.cpp
    test_score_util.cpp
    test_score_sequence.cpp
    test_perplexity.cpp
)

target_link_libraries(lattice_tests
    PRIVATE
        lattice
        lattice_bench_lib
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(lattice_tests)
