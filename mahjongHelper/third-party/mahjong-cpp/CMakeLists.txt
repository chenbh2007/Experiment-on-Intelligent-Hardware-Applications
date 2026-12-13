cmake_minimum_required(VERSION 3.16)
project(mahjong-cpp VERSION 0.9.8)

if(POLICY CMP0167)
  cmake_policy(SET CMP0167 NEW)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_definitions("-DPROJECT_NAME=\"${PROJECT_NAME}\"")
add_definitions("-DPROJECT_VERSION=\"${${PROJECT_NAME}_VERSION}\"")

option(LANG_EN "Enable English language support" OFF)
if(LANG_EN)
  add_definitions(-DLANG_EN)
  message(STATUS "Enable English language support")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif()

if(MSVC)
  add_definitions(-D_CRT_SECURE_NO_WARNINGS)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /wd4996")
  add_compile_options("$<$<C_COMPILER_ID:MSVC>:/utf-8>")
  add_compile_options("$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")
endif()

# cJSON (vendored in third-party/cJSON)
set(CJSON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../cjson")
if(NOT TARGET cjson)
  add_library(cjson STATIC "${CJSON_DIR}/cJSON.c")
  target_include_directories(cjson PUBLIC
    "${CJSON_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
  )
  if(UNIX AND NOT APPLE)
    target_link_libraries(cjson PRIVATE m)
  endif()
endif()

option(BUILD_SERVER "build server programs." OFF)
option(BUILD_TEST "build test programs." OFF)
option(BUILD_SAMPLES "build sample programs." OFF)
option(BUILD_TOOLS "build tool programs." OFF)
option(ENABLE_OPENMP "enable OpenMP parallel loops." OFF)
option(ENABLE_ASSERT_IN_RELEASE "enable assert in release builds." OFF)

if(ENABLE_OPENMP)
  find_package(OpenMP REQUIRED)
endif()

if(ENABLE_ASSERT_IN_RELEASE)
  add_compile_options(
    "$<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:MSVC>>:/UNDEBUG>"
    "$<$<AND:$<CONFIG:Release>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-UNDEBUG>")
endif()

# Build mahjong-cpp

# Set stack size to 100MB.
if (MSVC)
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} /STACK:104857600")
elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
  #set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--stack,104857600")
endif()

include_directories(src)

# Define variables
set(LIB_NAME mahjong-cpp)

file(GLOB_RECURSE SRC_FILES src/mahjong/*.cpp)
add_library(${LIB_NAME} ${SRC_FILES})
target_include_directories(${LIB_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(${LIB_NAME} PRIVATE cjson)
if(ENABLE_OPENMP)
  target_compile_options(${LIB_NAME} PUBLIC ${OpenMP_CXX_FLAGS})
endif()

if (CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/install" CACHE PATH "default install path" FORCE)
endif()
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/data/config/ DESTINATION ${CMAKE_INSTALL_PREFIX}/bin)

if(BUILD_SERVER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/server")
  add_subdirectory(src/server)
endif()

if(BUILD_TEST AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/test")
  add_subdirectory(src/test)
endif()

if(BUILD_SAMPLES AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/samples")
  add_subdirectory(src/samples)
endif()

if(BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/tools")
  add_subdirectory(src/tools)
endif()
