cmake_minimum_required(VERSION 3.24)
project(weight_xray LANGUAGES C CXX)

if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR
)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

# Locate Homebrew / system static or shared zstd & lz4
set(HOMEBREW_PREFIX "/opt/homebrew")
find_path(ZSTD_INCLUDE_DIR zstd.h HINTS "${HOMEBREW_PREFIX}/include" /usr/local/include)
find_path(LZ4_INCLUDE_DIR lz4.h HINTS "${HOMEBREW_PREFIX}/include" /usr/local/include)

find_library(ZSTD_STATIC_LIB NAMES libzstd.a zstd HINTS "${HOMEBREW_PREFIX}/lib" /usr/local/lib REQUIRED)
find_library(LZ4_STATIC_LIB NAMES liblz4.a lz4 HINTS "${HOMEBREW_PREFIX}/lib" /usr/local/lib REQUIRED)

set(WXRAY_SOURCES
    csrc/bindings.cpp
    csrc/core/mmap_arena.cpp
    csrc/core/thread_pool.cpp
    csrc/core/sha256.cpp
    csrc/probes/p1_p2_p3.cpp
    csrc/probes/p4_spatial.cpp
    csrc/probes/p5_coupling.cpp
    csrc/probes/p6_consensus.cpp
    csrc/probes/p7_codecs.cpp
    csrc/probes/p8_quant_advisor.cpp
    csrc/sim/sim_engine.cpp
    csrc/harness/neon_runner.cpp
)

if(APPLE)
    list(APPEND WXRAY_SOURCES csrc/harness/metal_runner.mm)
endif()

nanobind_add_module(_wxray_core STABLE_ABI ${WXRAY_SOURCES})

target_include_directories(_wxray_core PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${ZSTD_INCLUDE_DIR}"
    "${LZ4_INCLUDE_DIR}"
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(_wxray_core PRIVATE -O3 -mcpu=native -fno-math-errno)
else()
    target_compile_options(_wxray_core PRIVATE -O3)
endif()

target_link_libraries(_wxray_core PRIVATE
    "${ZSTD_STATIC_LIB}"
    "${LZ4_STATIC_LIB}"
)

if(APPLE)
    target_compile_options(_wxray_core PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_link_libraries(_wxray_core PRIVATE
        compression
        "-framework Foundation"
        "-framework Metal"
    )
endif()

install(TARGETS _wxray_core LIBRARY DESTINATION weight_xray)
