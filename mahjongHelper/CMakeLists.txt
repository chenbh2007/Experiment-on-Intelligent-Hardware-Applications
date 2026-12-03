cmake_minimum_required(VERSION 3.22)
project(mahjongHelper LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Top-level build switches: default to board client + LibTorch-free YOLO libraries.
option(BUILD_CLIENT     "Build AscendCL mahjong client (mahjongCalculater)" ON)
option(BUILD_PREPROCESS "Build YOLO preprocessing & label map library (yolo_preprocess)" ON)
option(BUILD_DECODE     "Build YOLO OBB decode/NMS library (yolo_decode)" ON)
option(BUILD_ENHANCE    "Build YOLO dataset augmentation tool (enhanceData)" OFF)
option(BUILD_TRAIN      "Build LibTorch training executable in YOLO/ (train)" OFF)

if(BUILD_CLIENT)
    set(BUILD_PREPROCESS ON CACHE BOOL "Required by mahjongCalculater" FORCE)
    set(BUILD_DECODE     ON CACHE BOOL "Required by mahjongCalculater" FORCE)
endif()

add_subdirectory(YOLO)

if(BUILD_CLIENT)
    # ---------- OpenCV for client ----------
    find_package(OpenCV 4 REQUIRED
        COMPONENTS core imgproc videoio highgui
        OPTIONAL_COMPONENTS imgcodecs
    )

    # ---------- AscendCL (CANN) ----------
    set(ASCEND_CANN_PATH "" CACHE PATH
        "Path to Ascend CANN toolkit root (e.g. /usr/local/Ascend/ascend-toolkit/latest)"
    )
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

    get_filename_component(ASCENDCL_LIBRARY_DIR "${ASCENDCL_LIBRARY}" DIRECTORY)

    add_library(AscendCL::ascendcl UNKNOWN IMPORTED)
    set_target_properties(AscendCL::ascendcl PROPERTIES
        IMPORTED_LOCATION "${ASCENDCL_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${ASCENDCL_INCLUDE_DIR}"
    )

    # ---------- Client executable ----------
    add_executable(mahjongCalculater
        mahjongCalculater.cpp
    )
    target_include_directories(mahjongCalculater PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(mahjongCalculater PRIVATE
        yolo_preprocess
        yolo_decode
        AscendCL::ascendcl
    )

    if(TARGET opencv_core AND TARGET opencv_imgproc AND TARGET opencv_videoio AND TARGET opencv_highgui)
        target_link_libraries(mahjongCalculater PRIVATE
            opencv_core
            opencv_imgproc
            opencv_videoio
            opencv_highgui
        )
        if(TARGET opencv_imgcodecs)
            target_link_libraries(mahjongCalculater PRIVATE opencv_imgcodecs)
        endif()
    else()
        target_include_directories(mahjongCalculater PRIVATE ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(mahjongCalculater PRIVATE ${OpenCV_LIBS})
    endif()

    set_target_properties(mahjongCalculater PROPERTIES
        BUILD_RPATH "${ASCENDCL_LIBRARY_DIR}"
    )
endif()
