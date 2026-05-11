add_library(lattice_bench_lib
    score_util.cpp
)

target_include_directories(lattice_bench_lib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(lattice_bench_lib
    PUBLIC
        lattice
)

add_executable(lattice_eval
    lattice_eval.cpp
)

target_link_libraries(lattice_eval
    PRIVATE
        lattice_bench_lib
)

add_executable(lattice_perplexity
    lattice_perplexity.cpp
)

target_link_libraries(lattice_perplexity
    PRIVATE
        lattice_bench_lib
)
