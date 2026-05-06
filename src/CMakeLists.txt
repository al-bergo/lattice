add_library(lattice
    arena.cpp
    graph.cpp
    model.cpp
    bias.cpp
    decoder.cpp
)

target_include_directories(lattice
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/include
        ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include
)

target_link_libraries(lattice
    PRIVATE
        llama
        ggml
)
