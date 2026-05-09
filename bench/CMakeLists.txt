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
