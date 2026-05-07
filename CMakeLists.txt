cmake_minimum_required(VERSION 3.14)
project(lattice VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build llama.cpp as a library (disable examples/tests for faster builds)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/llama.cpp)

# Lattice library
add_subdirectory(src)

# CLI tools
add_subdirectory(tools)

# Benchmark harness library
add_subdirectory(bench)

# Tests
option(LATTICE_BUILD_TESTS "Build tests" ON)
if(LATTICE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
