# SPDX-License-Identifier: MIT OR Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(riscon_cpp_kernels CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Cores 22 and 24 document IEEE-double results that do not depend on fused multiply-add
# contraction. GCC in GNU mode defaults to -ffp-contract=fast (ISO mode: off) and Clang
# defaults to -ffp-contract=on, so contraction is disabled explicitly so results do not
# depend on the consumer's language dialect.
set(QC_FP_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set(QC_FP_FLAGS -ffp-contract=off)
else()
  message(WARNING "Compiler '${CMAKE_CXX_COMPILER_ID}' (frontend '${CMAKE_CXX_COMPILER_FRONTEND_VARIANT}') is not GCC/Clang (non-MSVC frontend)/AppleClang; -ffp-contract=off was not added automatically and Cores 22/24 exact-rounding guarantees require disabling FP contraction manually.")
endif()

find_package(Threads REQUIRED)

add_library(riscon_cpp_kernels_core21 INTERFACE)
target_include_directories(riscon_cpp_kernels_core21 INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/core21_columnar/include)
target_compile_features(riscon_cpp_kernels_core21 INTERFACE cxx_std_20)
add_library(riscon_cpp_kernels::core21 ALIAS riscon_cpp_kernels_core21)

add_library(riscon_cpp_kernels_core22 INTERFACE)
target_include_directories(riscon_cpp_kernels_core22 INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/core22_aad/include)
target_compile_features(riscon_cpp_kernels_core22 INTERFACE cxx_std_20)
target_compile_options(riscon_cpp_kernels_core22 INTERFACE ${QC_FP_FLAGS})
target_link_libraries(riscon_cpp_kernels_core22 INTERFACE Threads::Threads)
add_library(riscon_cpp_kernels::core22 ALIAS riscon_cpp_kernels_core22)

add_library(riscon_cpp_kernels_core24 INTERFACE)
target_include_directories(riscon_cpp_kernels_core24 INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/core24_sparse/include)
target_compile_features(riscon_cpp_kernels_core24 INTERFACE cxx_std_20)
target_compile_options(riscon_cpp_kernels_core24 INTERFACE ${QC_FP_FLAGS})
add_library(riscon_cpp_kernels::core24 ALIAS riscon_cpp_kernels_core24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT (CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"))
    message(FATAL_ERROR "Standalone riscon_cpp_kernels test/benchmark build targets GCC/Clang/AppleClang only (got '${CMAKE_CXX_COMPILER_ID}', frontend '${CMAKE_CXX_COMPILER_FRONTEND_VARIANT}').")
  endif()
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  add_compile_options($<$<CONFIG:Release>:-O3>)

  option(QC_NATIVE "Tune generated code for the build host CPU (-march/-mcpu=native)" OFF)
  if(QC_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-march=native QC_HAS_MARCH_NATIVE)
    check_cxx_compiler_flag(-mcpu=native QC_HAS_MCPU_NATIVE)
    if(QC_HAS_MARCH_NATIVE)
      set(QC_NATIVE_FLAG -march=native)
    elseif(QC_HAS_MCPU_NATIVE)
      set(QC_NATIVE_FLAG -mcpu=native)
    else()
      message(FATAL_ERROR "QC_NATIVE=ON requested, but compiler supports neither -march=native nor -mcpu=native")
    endif()
    add_compile_options(${QC_NATIVE_FLAG})
    message(STATUS "QC_NATIVE enabled with flag: ${QC_NATIVE_FLAG}")
  endif()
  add_compile_options(-Wall -Wextra -Wno-unknown-pragmas)

  # Warnings as errors for every test and benchmark translation unit (enabled in CI).
  option(QC_WERROR "Treat warnings as errors on all targets" OFF)
  if(QC_WERROR)
    add_compile_options(-Werror)
  endif()

  # Sanitizer builds of tests and benchmarks: ASan+UBSan (-DQC_SANITIZE=ON) or TSan (-DQC_TSAN=ON).
  option(QC_SANITIZE "Build tests and benchmarks with ASan+UBSan (fatal on UB)" OFF)
  option(QC_TSAN "Build tests and benchmarks with ThreadSanitizer (mutually exclusive with QC_SANITIZE)" OFF)
  if(QC_SANITIZE AND QC_TSAN)
    message(FATAL_ERROR "QC_SANITIZE (ASan+UBSan) and QC_TSAN (ThreadSanitizer) are mutually exclusive")
  endif()
  set(QC_SAN_COMPILE_FLAGS "")
  set(QC_SAN_LINK_FLAGS "")
  if(QC_SANITIZE)
    set(QC_SAN_COMPILE_FLAGS -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=undefined,float-cast-overflow -fno-omit-frame-pointer -O1)
    set(QC_SAN_LINK_FLAGS -fsanitize=address,undefined,float-cast-overflow)
  elseif(QC_TSAN)
    set(QC_SAN_COMPILE_FLAGS -fsanitize=thread -fno-omit-frame-pointer -O1)
    set(QC_SAN_LINK_FLAGS -fsanitize=thread)
  endif()

  enable_testing()

  add_executable(test_columnar tests/test_columnar.cpp)
  target_link_libraries(test_columnar riscon_cpp_kernels::core21)
  add_test(NAME columnar COMMAND test_columnar)
  add_executable(bench_columnar bench/bench_columnar.cpp)
  target_link_libraries(bench_columnar riscon_cpp_kernels::core21 Threads::Threads)

  add_executable(test_sparse tests/test_sparse.cpp)
  target_link_libraries(test_sparse riscon_cpp_kernels::core24)
  add_test(NAME sparse COMMAND test_sparse)
  add_executable(bench_sparse bench/bench_sparse.cpp)
  target_link_libraries(bench_sparse riscon_cpp_kernels::core24)

  add_executable(test_aad tests/test_aad.cpp)
  target_link_libraries(test_aad riscon_cpp_kernels::core22)
  add_test(NAME aad COMMAND test_aad)
  add_executable(bench_aad bench/bench_aad.cpp)
  target_link_libraries(bench_aad riscon_cpp_kernels::core22)

  add_executable(test_negative_controls tests/test_negative_controls.cpp)
  target_link_libraries(test_negative_controls riscon_cpp_kernels::core21 riscon_cpp_kernels::core22 riscon_cpp_kernels::core24)
  target_compile_definitions(test_negative_controls PRIVATE QC_MC_INTERNAL_TEST_HOOKS)
  add_test(NAME negative_controls COMMAND test_negative_controls)

  # Global operator new/delete injection test is kept separate from ASan/TSan binaries
  # so it never collides with Linux Clang/GCC sanitizer allocator interceptors.
  if(NOT QC_SANITIZE AND NOT QC_TSAN)
    add_executable(test_alloc_controls tests/test_alloc_controls.cpp)
    target_link_libraries(test_alloc_controls riscon_cpp_kernels::core21 riscon_cpp_kernels::core24)
    add_test(NAME alloc_controls COMMAND test_alloc_controls)
  endif()

  if(QC_SANITIZE OR QC_TSAN)
    foreach(tgt test_columnar bench_columnar test_sparse bench_sparse test_aad bench_aad test_negative_controls)
      target_compile_options(${tgt} PRIVATE ${QC_SAN_COMPILE_FLAGS})
      target_link_options(${tgt} PRIVATE ${QC_SAN_LINK_FLAGS})
    endforeach()
  endif()

  # ---- benchmark CLI negative checks -------------------------------------------
  # Every malformed / out-of-range / surplus-argument invocation must exit with status 2 exactly.
  add_test(NAME bench_cli_rejects
           COMMAND ${CMAKE_COMMAND}
                   -DBENCH_COLUMNAR=$<TARGET_FILE:bench_columnar>
                   -DBENCH_AAD=$<TARGET_FILE:bench_aad>
                   -DBENCH_SPARSE=$<TARGET_FILE:bench_sparse>
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/expect_cli_rc.cmake)
endif()
