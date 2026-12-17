cmake_minimum_required(VERSION 3.22)
project(mahjongHelper LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Top-level build switches: default to board client + LibTorch-free YOLO libraries.
option(BUILD_CLIENT     "Build mahjong client (mahjongCalculator)" ON)
option(BUILD_PREPROCESS "Build YOLO preprocessing & label map library (yolo_preprocess)" ON)
option(BUILD_DECODE     "Build YOLO OBB decode/NMS library (yolo_decode)" ON)
option(BUILD_ENHANCE          "Build YOLO dataset augmentation tool (enhanceData)" OFF)
option(BUILD_TRAIN            "Build LibTorch training executable in YOLO/ (train)" OFF)
option(BUILD_CALCULATOR       "Build Riichi Mahjong scoring library (mahjong_calculator)" ON)
option(BUILD_CALCULATOR_TESTS "Build calculator unit tests (test_calculator)" OFF)
option(BUILD_ROI              "Build ROI grouping library (detect_roi)" ON)
option(BUILD_ROI_TESTS        "Build detectROI unit tests (test_detect_roi)" OFF)
option(ON_BOARD               "Enable on-board OLED (SSD1306) and I2C joystick support in mahjongCalculator" OFF)
option(XWINDOW_FORWARD        "Enable OpenCV HighGUI visualization window in mahjongCalculator" OFF)
option(Release                "Disable debug result.mp4 video recording in mahjongCalculator" OFF)

set(INFER_BACKEND "ASCEND" CACHE STRING "Inference backend implementation (ASCEND, ONNX, VLLM)")
set_property(CACHE INFER_BACKEND PROPERTY STRINGS ASCEND ONNX VLLM)

if(BUILD_CLIENT)
    set(BUILD_PREPROCESS ON CACHE BOOL "Required by mahjongCalculator" FORCE)
    set(BUILD_DECODE     ON CACHE BOOL "Required by mahjongCalculator" FORCE)
    set(BUILD_CALCULATOR ON CACHE BOOL "Required by mahjongCalculator" FORCE)
    set(BUILD_ROI        ON CACHE BOOL "Required by mahjongCalculator" FORCE)
endif()
if(BUILD_ROI_TESTS)
    set(BUILD_ROI        ON CACHE BOOL "Required by test_detect_roi" FORCE)
endif()
if(BUILD_ROI)
    set(BUILD_DECODE     ON CACHE BOOL "Required by detect_roi" FORCE)
    set(BUILD_CALCULATOR ON CACHE BOOL "Required by detect_roi" FORCE)
endif()

add_subdirectory(YOLO)
if(BUILD_CALCULATOR)
    add_subdirectory(calculator)
endif()

if(BUILD_ROI)
    add_library(detect_roi STATIC
        detectROI.hpp
        detectROI.cpp
    )
    target_include_directories(detect_roi PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/third-party/mahjong-cpp/src"
    )
    target_link_libraries(detect_roi PUBLIC yolo_decode mahjong_calculator)

    if(BUILD_ROI_TESTS)
        add_executable(test_detect_roi
            test_detect_roi.cpp
        )
        target_link_libraries(test_detect_roi PRIVATE detect_roi)
    endif()
endif()

if(BUILD_CLIENT)
    # ---------- OpenCV for client ----------
    find_package(OpenCV 4 REQUIRED
        COMPONENTS core imgproc videoio highgui
        OPTIONAL_COMPONENTS imgcodecs
    )
    find_package(Threads REQUIRED)

    # ---------- Decoupled inference backend ----------
    string(TOUPPER "${INFER_BACKEND}" _infer_backend_upper)
    set(_backend_rpaths "")

    if(_infer_backend_upper STREQUAL "ASCEND")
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
        list(APPEND _backend_rpaths "${ASCENDCL_LIBRARY_DIR}")

        add_library(AscendCL::ascendcl UNKNOWN IMPORTED)
        set_target_properties(AscendCL::ascendcl PROPERTIES
            IMPORTED_LOCATION "${ASCENDCL_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${ASCENDCL_INCLUDE_DIR}"
        )

        add_library(infer_backend STATIC
            backend/InferBackend.hpp
            backend/AscendBackend.cpp
        )
        target_include_directories(infer_backend
            PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}"
            PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/backend"
        )
        target_link_libraries(infer_backend PRIVATE
            AscendCL::ascendcl
            Threads::Threads
        )
    elseif(_infer_backend_upper STREQUAL "ONNX" OR _infer_backend_upper STREQUAL "ORT")
        set(ONNXRUNTIME_ROOT "" CACHE PATH
            "Path to ONNX Runtime root (e.g. /opt/onnxruntime-linux-x64-gpu-1.21.0)"
        )
        set(_ort_hints)
        if(ONNXRUNTIME_ROOT)
            list(APPEND _ort_hints "${ONNXRUNTIME_ROOT}")
        endif()
        if(DEFINED ENV{ONNXRUNTIME_ROOT} AND NOT "$ENV{ONNXRUNTIME_ROOT}" STREQUAL "")
            list(APPEND _ort_hints "$ENV{ONNXRUNTIME_ROOT}")
        endif()
        if(DEFINED ENV{ORT_ROOT} AND NOT "$ENV{ORT_ROOT}" STREQUAL "")
            list(APPEND _ort_hints "$ENV{ORT_ROOT}")
        endif()
        list(APPEND _ort_hints
            "/opt/onnxruntime"
        )

        find_path(ONNXRUNTIME_INCLUDE_DIR
            NAMES onnxruntime_cxx_api.h
            HINTS ${_ort_hints}
            PATH_SUFFIXES
                include
                include/onnxruntime
                include/onnxruntime/core/session
                onnxruntime
                onnxruntime/core/session
        )
        find_library(ONNXRUNTIME_LIBRARY
            NAMES onnxruntime
            HINTS ${_ort_hints}
            PATH_SUFFIXES
                lib
                lib64
                lib/x86_64-linux-gnu
                lib/aarch64-linux-gnu
        )

        if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
            message(FATAL_ERROR
                "ONNX Runtime C++ SDK (onnxruntime_cxx_api.h + libonnxruntime.so) not found. "
                "Install libonnxruntime-dev (e.g. sudo apt install libonnxruntime-dev) "
                "or pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-..."
            )
        endif()

        get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
        list(APPEND _backend_rpaths "${ONNXRUNTIME_LIBRARY_DIR}")

        add_library(OnnxRuntime::onnxruntime UNKNOWN IMPORTED)
        set_target_properties(OnnxRuntime::onnxruntime PROPERTIES
            IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}"
        )

        add_library(infer_backend STATIC
            backend/InferBackend.hpp
            backend/OnnxBackend.cpp
        )
        target_include_directories(infer_backend
            PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}"
            PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/backend"
        )
        target_link_libraries(infer_backend PRIVATE
            OnnxRuntime::onnxruntime
            Threads::Threads
        )
    elseif(_infer_backend_upper STREQUAL "VLLM")
        find_package(yaml-cpp CONFIG REQUIRED)
        if(NOT TARGET cjson)
            add_library(cjson STATIC
                "${CMAKE_CURRENT_SOURCE_DIR}/third-party/cjson/cJSON.c"
            )
            target_include_directories(cjson PUBLIC
                "${CMAKE_CURRENT_SOURCE_DIR}/third-party/cjson"
            )
            if(UNIX)
                target_link_libraries(cjson PRIVATE m)
            endif()
        endif()

        add_library(infer_backend STATIC
            backend/InferBackend.hpp
            backend/VllmBackend.cpp
        )
        target_include_directories(infer_backend
            PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}"
            PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/backend"
        )
        target_link_libraries(infer_backend PRIVATE
            yolo_preprocess
            cjson
            Threads::Threads
        )
        if(TARGET yaml-cpp::yaml-cpp)
            target_link_libraries(infer_backend PRIVATE yaml-cpp::yaml-cpp)
        elseif(TARGET yaml-cpp)
            target_link_libraries(infer_backend PRIVATE yaml-cpp)
        else()
            target_include_directories(infer_backend PRIVATE ${YAML_CPP_INCLUDE_DIR})
            target_link_libraries(infer_backend PRIVATE ${YAML_CPP_LIBRARIES})
        endif()
        if(TARGET opencv_core AND TARGET opencv_imgcodecs)
            target_link_libraries(infer_backend PRIVATE opencv_core opencv_imgcodecs)
        else()
            target_include_directories(infer_backend PRIVATE ${OpenCV_INCLUDE_DIRS})
            target_link_libraries(infer_backend PRIVATE ${OpenCV_LIBS})
        endif()
    else()
        message(FATAL_ERROR
            "Unsupported INFER_BACKEND='${INFER_BACKEND}'. Supported values: ASCEND, ONNX, VLLM"
        )
    endif()

    # ---------- Plane heqie engine (mahjong-cpp) ----------
    add_subdirectory(third-party/mahjong-cpp)

    # ---------- Client executables ----------
    add_executable(mahjongCalculator
        mahjongCalculator.cpp
    )
    add_executable(agariCalculator
        agariCalculator.cpp
    )

    if(ON_BOARD)
        add_subdirectory(OLEDDriver)
    endif()

    foreach(_app_target IN ITEMS mahjongCalculator agariCalculator)
        target_link_libraries(${_app_target} PRIVATE
            infer_backend
            yolo_preprocess
            yolo_decode
            detect_roi
            mahjong_calculator
            Threads::Threads
        )
        if(ON_BOARD)
            target_link_libraries(${_app_target} PRIVATE oled_driver)
            target_compile_definitions(${_app_target} PRIVATE ON_BOARD)
        endif()
        if(XWINDOW_FORWARD)
            target_compile_definitions(${_app_target} PRIVATE XWINDOW_FORWARD)
        endif()
        if(Release)
            target_compile_definitions(${_app_target} PRIVATE Release)
        endif()
    endforeach()

    target_link_libraries(mahjongCalculator PRIVATE mahjong-cpp)
    add_custom_command(TARGET mahjongCalculator POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/third-party/mahjong-cpp/data/config/suits_table.bin"
            "${CMAKE_CURRENT_SOURCE_DIR}/third-party/mahjong-cpp/data/config/honors_table.bin"
            "${CMAKE_CURRENT_SOURCE_DIR}/third-party/mahjong-cpp/data/config/suits_patterns.json"
            "${CMAKE_CURRENT_SOURCE_DIR}/third-party/mahjong-cpp/data/config/honors_patterns.json"
            "$<TARGET_FILE_DIR:mahjongCalculator>"
        COMMENT "Copying mahjong-cpp runtime lookup tables"
    )

    add_executable(prelabel_video
        prelabel_video.cpp
    )
    target_link_libraries(prelabel_video PRIVATE
        infer_backend
        yolo_preprocess
        yolo_decode
    )

    foreach(_client_target IN ITEMS mahjongCalculator agariCalculator prelabel_video)
        target_include_directories(${_client_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        if(TARGET opencv_core AND TARGET opencv_imgproc AND TARGET opencv_videoio AND TARGET opencv_highgui)
            target_link_libraries(${_client_target} PRIVATE
                opencv_core
                opencv_imgproc
                opencv_videoio
                opencv_highgui
            )
            if(TARGET opencv_imgcodecs)
                target_link_libraries(${_client_target} PRIVATE opencv_imgcodecs)
            endif()
        else()
            target_include_directories(${_client_target} PRIVATE ${OpenCV_INCLUDE_DIRS})
            target_link_libraries(${_client_target} PRIVATE ${OpenCV_LIBS})
        endif()
        if(_backend_rpaths)
            set_target_properties(${_client_target} PROPERTIES
                BUILD_RPATH "${_backend_rpaths}"
            )
        endif()
    endforeach()
endif()
