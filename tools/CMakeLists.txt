add_executable(lattice_cli lattice_cli.cpp)
target_link_libraries(lattice_cli PRIVATE lattice)

add_executable(lattice_bench lattice_bench.cpp)
target_link_libraries(lattice_bench PRIVATE lattice)
