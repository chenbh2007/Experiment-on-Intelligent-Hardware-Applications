cmake_minimum_required(VERSION 3.22)
project(mahjong_yolo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Standalone YOLO module switches (parent CMakeLists.txt can pre-set these cache options).
option(BUILD_PREPROCESS "Build LibTorch-free preprocessing & label map library (yolo_preprocess)" ON)
option(BUILD_DECODE     "Build LibTorch-free OBB decode/NMS static library (yolo_decode)" ON)
option(BUILD_ENHANCE    "Build dataset augmentation tool (enhanceData)" ON)
option(BUILD_TRAIN      "Build LibTorch training executable (train)" ON)

set(_need_preprocess OFF)
if(BUILD_PREPROCESS OR BUILD_TRAIN)
    set(_need_preprocess ON)
endif()

# ---------- OpenCV (request only required modules) ----------
set(_opencv_required_components core)
if(_need_preprocess OR BUILD_DECODE OR BUILD_ENHANCE OR BUILD_TRAIN)
    list(APPEND _opencv_required_components imgproc)
endif()
if(BUILD_ENHANCE OR BUILD_TRAIN)
    list(APPEND _opencv_required_components imgcodecs)
endif()

find_package(OpenCV 4 REQUIRED COMPONENTS ${_opencv_required_components})

function(yolo_link_opencv target_name scope)
    set(_all_found TRUE)
    set(_targets)
    foreach(_comp IN LISTS ARGN)
        if(TARGET "opencv_${_comp}")
            list(APPEND _targets "opencv_${_comp}")
        else()
            set(_all_found FALSE)
        endif()
    endforeach()
    if(_all_found AND _targets)
        target_link_libraries(${target_name} ${scope} ${_targets})
    else()
        target_include_directories(${target_name} ${scope} ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(${target_name} ${scope} ${OpenCV_LIBS})
    endif()
endfunction()

function(yolo_link_yaml_cpp target_name scope)
    if(TARGET yaml-cpp::yaml-cpp)
        target_link_libraries(${target_name} ${scope} yaml-cpp::yaml-cpp)
    elseif(TARGET yaml-cpp)
        target_link_libraries(${target_name} ${scope} yaml-cpp)
    else()
        target_include_directories(${target_name} ${scope} ${YAML_CPP_INCLUDE_DIR})
        target_link_libraries(${target_name} ${scope} ${YAML_CPP_LIBRARIES})
    endif()
endfunction()

# ---------- 1. Pure C++ / OpenCV Preprocessing & Label Map Library ----------
if(_need_preprocess)
    find_package(yaml-cpp CONFIG REQUIRED)

    add_library(yolo_preprocess STATIC
        preprocess.cpp
        preprocess.hpp
    )
    target_include_directories(yolo_preprocess PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    yolo_link_opencv(yolo_preprocess PUBLIC core)
    yolo_link_opencv(yolo_preprocess PRIVATE imgproc)
    yolo_link_yaml_cpp(yolo_preprocess PRIVATE)
endif()

# ---------- 2. Pure C++ / OpenCV OBB Decode & NMS Library ----------
if(BUILD_DECODE)
    add_library(yolo_decode STATIC
        decode.cpp
        decode.hpp
    )
    target_include_directories(yolo_decode PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    yolo_link_opencv(yolo_decode PUBLIC core)
    yolo_link_opencv(yolo_decode PRIVATE imgproc)
endif()

# ---------- 3. Dataset Augmentation Tool (No LibTorch / yaml-cpp required) ----------
if(BUILD_ENHANCE)
    add_executable(enhanceData
        enhanceData.cpp
        toml.hpp
    )
    target_include_directories(enhanceData PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    yolo_link_opencv(enhanceData PRIVATE core imgproc imgcodecs)
endif()

# ---------- 4. LibTorch Training Module (PC / Colab GPU) ----------
if(BUILD_TRAIN)
    # Help CMake/Torch locate nvcc when /usr/local/cuda/bin is not in PATH (e.g. Colab SSH).
    if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND EXISTS "/usr/local/cuda/bin/nvcc")
        set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
    endif()

    find_package(Torch REQUIRED)
    find_package(CUDAToolkit QUIET)

    add_library(yolo_train_common STATIC
        YoloDataset.cpp
        YoloDataset.hpp
        YOLOStructure.hpp
    )
    target_include_directories(yolo_train_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(yolo_train_common PUBLIC
        yolo_preprocess
        ${TORCH_LIBRARIES}
    )
    yolo_link_opencv(yolo_train_common PRIVATE imgcodecs)

    if(TARGET CUDA::cudart)
        target_link_libraries(yolo_train_common PUBLIC CUDA::cudart)
    endif()

    # Preserve ABI/compiler flags required by the selected LibTorch distribution.
    if(TORCH_CXX_FLAGS)
        separate_arguments(YOLO_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
        target_compile_options(yolo_train_common PUBLIC ${YOLO_TORCH_CXX_FLAGS})
    endif()

    target_precompile_headers(yolo_train_common PUBLIC
        <torch/torch.h>
        <opencv2/core.hpp>
    )

    add_executable(train
        train.cpp
        toml.hpp
    )
    target_link_libraries(train PRIVATE yolo_train_common)
    yolo_link_opencv(train PRIVATE imgproc)
    target_precompile_headers(train REUSE_FROM yolo_train_common)

    add_executable(finetune
        finetune.cpp
        toml.hpp
    )
    target_link_libraries(finetune PRIVATE yolo_train_common)
    yolo_link_opencv(finetune PRIVATE imgproc)
    target_precompile_headers(finetune REUSE_FROM yolo_train_common)

    add_executable(expand_head
        expand_head.cpp
        toml.hpp
    )
    target_link_libraries(expand_head PRIVATE yolo_train_common)
    target_precompile_headers(expand_head REUSE_FROM yolo_train_common)

    add_executable(expand_input
        expand_input.cpp
        toml.hpp
    )
    target_link_libraries(expand_input PRIVATE yolo_train_common)
    target_precompile_headers(expand_input REUSE_FROM yolo_train_common)
endif()
