cmake_minimum_required(VERSION 3.10)

project(neon_matrix_multiplication CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Enable NEON instructionss
add_compile_options(-O3 -march=armv8-a+simd -mcpu=cortex-a53)

add_executable(neon_matrix_multiplication 
    src/main.cpp
    src/MatVecStd.hpp
    src/MatVecNeon.hpp
    src/MatVecNeonArm.hpp
)