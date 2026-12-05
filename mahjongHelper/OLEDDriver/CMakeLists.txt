cmake_minimum_required(VERSION 3.22)
project(mahjong_oled_driver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OLED_BUILD_DEMO  "Build OLED CLI demo executable (oled_demo)" ${PROJECT_IS_TOP_LEVEL})
option(OLED_BUILD_TESTS "Build OLED driver unit tests (oled_test)" ${PROJECT_IS_TOP_LEVEL})

# ---------- Core zero-dependency SSD1306 SPI driver library ----------
add_library(oled_driver STATIC
    LinuxTransport.cpp
    LinuxTransport.hpp
    SSD1306.cpp
    SSD1306.hpp
    Font5x7.hpp
)
add_library(oled::driver ALIAS oled_driver)

target_include_directories(oled_driver PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(oled_driver PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(oled_driver PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------- Optional OpenCV 4 header-only bridge (OledOpenCV.hpp) ----------
find_package(OpenCV 4 QUIET COMPONENTS core imgproc)
if(OpenCV_FOUND)
    add_library(oled_opencv INTERFACE)
    add_library(oled::opencv ALIAS oled_opencv)
    target_link_libraries(oled_opencv INTERFACE oled_driver)
    if(TARGET opencv_core AND TARGET opencv_imgproc)
        target_link_libraries(oled_opencv INTERFACE opencv_core opencv_imgproc)
    else()
        target_include_directories(oled_opencv INTERFACE ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(oled_opencv INTERFACE ${OpenCV_LIBS})
    endif()
endif()

# ---------- Optional CLI Demo ----------
if(OLED_BUILD_DEMO)
    add_executable(oled_demo demo.cpp)
    target_link_libraries(oled_demo PRIVATE oled_driver)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(oled_demo PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

# ---------- Optional Unit Tests ----------
if(OLED_BUILD_TESTS)
    include(CTest)
    add_executable(oled_test test_oled.cpp)
    target_link_libraries(oled_test PRIVATE oled_driver)
    if(TARGET oled_opencv)
        target_link_libraries(oled_test PRIVATE oled_opencv)
        target_compile_definitions(oled_test PRIVATE OLED_TEST_HAS_OPENCV=1)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(oled_test PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME oled_driver_tests COMMAND oled_test)
endif()
