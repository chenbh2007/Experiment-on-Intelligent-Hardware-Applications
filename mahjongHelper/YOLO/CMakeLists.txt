cmake_minimum_required(VERSION 3.22)
project(mahjong_yolo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build switches: allow board-side builds without LibTorch/CUDA
# and PC/Colab training builds without AscendCL.
option(BUILD_PREPROCESS "Build LibTorch-free preprocessing & label map library (yolo_preprocess)" ON)
option(BUILD_DECODE     "Build LibTorch-free OBB decode/NMS static library (yolo_decode)" ON)
option(BUILD_ENHANCE    "Build dataset augmentation tool (enhanceData)" ON)
option(BUILD_TRAIN      "Build LibTorch training executable (train)" ON)
option(BUILD_CLIENT     "Build AscendCL board inference executable (client)" OFF)

set(_need_preprocess OFF)
if(BUILD_PREPROCESS OR BUILD_TRAIN OR BUILD_CLIENT)
    set(_need_preprocess ON)
endif()

set(_need_decode OFF)
if(BUILD_DECODE OR BUILD_CLIENT)
    set(_need_decode ON)
endif()

# ---------- OpenCV (request only required modules) ----------
set(_opencv_required_components core)
set(_opencv_optional_components)
if(_need_preprocess OR _need_decode OR BUILD_ENHANCE OR BUILD_TRAIN OR BUILD_CLIENT)
    list(APPEND _opencv_required_components imgproc)
endif()
if(BUILD_ENHANCE OR BUILD_TRAIN OR BUILD_CLIENT)
    list(APPEND _opencv_required_components imgcodecs)
endif()
if(BUILD_CLIENT)
    list(APPEND _opencv_required_components videoio)
    list(APPEND _opencv_optional_components highgui)
endif()

find_package(OpenCV 4 REQUIRED
    COMPONENTS ${_opencv_required_components}
    OPTIONAL_COMPONENTS ${_opencv_optional_components}
)

# Helper: link per-module OpenCV imported targets when available, else fallback to OpenCV_LIBS.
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

# Helper: link yaml-cpp across Debian/Ubuntu versions (yaml-cpp::yaml-cpp vs yaml-cpp).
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
if(_need_decode)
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
endif()

# ---------- 5. AscendCL Board Inference Client (Atlas 200I DK A2) ----------
if(BUILD_CLIENT)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/client.cpp")
        message(FATAL_ERROR
            "BUILD_CLIENT=ON requires client.cpp in ${CMAKE_CURRENT_SOURCE_DIR}, "
            "but client.cpp was not found."
        )
    endif()

    set(ASCEND_CANN_PATH "" CACHE PATH "Path to Ascend CANN toolkit root (e.g. /usr/local/Ascend/ascend-toolkit/latest)")
    set(_ascend_hints)
    if(ASCEND_CANN_PATH)
        list(APPEND _ascend_hints "${ASCEND_CANN_PATH}")
    endif()
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME} AND NOT "$ENV{ASCEND_TOOLKIT_HOME}" STREQUAL "")
        list(APPEND _ascend_hints "$ENV{ASCEND_TOOLKIT_HOME}")
    endif()
    if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        list(APPEND _ascend_hints "$ENV{ASCEND_HOME_PATH}")
    endif()
    list(APPEND _ascend_hints
        "/usr/local/Ascend/ascend-toolkit/latest"
        "$ENV{HOME}/Ascend/ascend-toolkit/latest"
    )

    find_path(ASCENDCL_INCLUDE_DIR
        NAMES acl/acl.h
        HINTS ${_ascend_hints}
        PATH_SUFFIXES include runtime/include acllib/include
    )
    find_library(ASCENDCL_LIBRARY
        NAMES ascendcl
        HINTS ${_ascend_hints}
        PATH_SUFFIXES lib64 runtime/lib64 acllib/lib64 aarch64-linux/lib64 x86_64-linux/lib64
    )

    if(NOT ASCENDCL_INCLUDE_DIR OR NOT ASCENDCL_LIBRARY)
        message(FATAL_ERROR
            "AscendCL (acl/acl.h + libascendcl.so) not found. "
            "Source CANN set_env.sh or pass -DASCEND_CANN_PATH=/usr/local/Ascend/ascend-toolkit/latest."
        )
    endif()

    add_library(AscendCL::ascendcl UNKNOWN IMPORTED)
    set_target_properties(AscendCL::ascendcl PROPERTIES
        IMPORTED_LOCATION "${ASCENDCL_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${ASCENDCL_INCLUDE_DIR}"
    )

    add_executable(client
        client.cpp
        toml.hpp
    )
    target_include_directories(client PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(client PRIVATE
        yolo_preprocess
        yolo_decode
        AscendCL::ascendcl
    )
    yolo_link_opencv(client PRIVATE core imgproc imgcodecs videoio)
    if(OpenCV_highgui_FOUND AND TARGET opencv_highgui)
        target_link_libraries(client PRIVATE opencv_highgui)
    endif()
endif()
