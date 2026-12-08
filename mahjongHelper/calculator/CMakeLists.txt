cmake_minimum_required(VERSION 3.22)
project(mahjong_calculator LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
endif()

option(BUILD_CALCULATOR_TESTS "Build Riichi Mahjong calculator unit tests" ON)

add_library(mahjong_calculator STATIC
    calculator.hpp
    mianzicalculator.cpp
    yakucalculator.cpp
    fucalculator.cpp
    scorecalculator.cpp
)
target_include_directories(mahjong_calculator
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(BUILD_CALCULATOR_TESTS)
    add_executable(test_calculator
        test_calculator.cpp
    )
    target_link_libraries(test_calculator PRIVATE mahjong_calculator)
endif()
