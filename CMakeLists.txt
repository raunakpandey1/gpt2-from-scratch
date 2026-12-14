# CMakeLists.txt: the build recipe. CMake reads this and writes the real build commands for you.
#   cmake -B build            (prepare a build folder; finds the compiler, OpenMP, and CUDA if present)
#   cmake --build build -j    (compile; -j = use all cores)
# It makes: build/gpt2_cpu (always), build/tokenize (test helper), build/gpt2_cuda (only if CUDA is found).
cmake_minimum_required(VERSION 3.18)
project(gpt2_from_scratch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)   # -O3; use -DCMAKE_BUILD_TYPE=Debug for gdb
endif()

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
find_package(OpenMP)   # optional: without it everything runs single-threaded

# ---------------- CPU engine ----------------
add_executable(gpt2_cpu cpu/main.cpp)
if(HAS_MARCH_NATIVE)
  target_compile_options(gpt2_cpu PRIVATE -march=native)   # enables AVX2/FMA on CPUs that have it
endif()
if(NOT MSVC)
  target_compile_options(gpt2_cpu PRIVATE -Wall -Wextra)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(gpt2_cpu PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(tokenize tests/tokenize_main.cpp)   # helper for scripts/test_tokenizer.py

option(ENABLE_ASAN "Build the CPU engine with AddressSanitizer + UBSan" OFF)
if(ENABLE_ASAN)
  target_compile_options(gpt2_cpu PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
  target_link_options(gpt2_cpu PRIVATE -fsanitize=address,undefined)
endif()

# ---------------- CUDA engine (built only if a CUDA compiler is found) ----------------
option(BUILD_CUDA "Build the CUDA engine if nvcc is available" ON)
option(USE_CUBLAS "Link cuBLAS for the --matmul cublas baseline" ON)
include(CheckLanguage)
check_language(CUDA)
if(BUILD_CUDA AND CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      set(CMAKE_CUDA_ARCHITECTURES native)          # compile for the GPU in this machine
    else()
      set(CMAKE_CUDA_ARCHITECTURES 75 86)            # GTX 16xx/RTX 20xx (75), RTX 30xx (86)
    endif()
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(gpt2_cuda cuda/main.cu)
  set_target_properties(gpt2_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(gpt2_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)   # source lines in Nsight
  if(OpenMP_CXX_FOUND AND NOT MSVC)
    target_compile_options(gpt2_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
    target_link_libraries(gpt2_cuda PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(USE_CUBLAS)
    target_compile_definitions(gpt2_cuda PRIVATE USE_CUBLAS)
    target_link_libraries(gpt2_cuda PRIVATE CUDA::cublas)
  endif()
  message(STATUS "CUDA engine: ON (architectures: ${CMAKE_CUDA_ARCHITECTURES})")
else()
  message(STATUS "CUDA engine: OFF (no CUDA compiler found) - building the CPU engine only")
endif()

# `ctest --test-dir build` runs this: the KV-cache self-test on the tiny test model in models/test/.
enable_testing()
add_test(NAME kv_cache_consistency
         COMMAND gpt2_cpu --model ${CMAKE_SOURCE_DIR}/models/test/test_model.bin
                 --vocab ${CMAKE_SOURCE_DIR}/models/test/vocab.hex --merges ${CMAKE_SOURCE_DIR}/models/test/merges.hex --check)
