cmake_minimum_required(VERSION 3.21)
project(rdna4_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Header-only INTERFACE library for AMD RDNA 4 (gfx1200 / gfx1201)
add_library(rdna4_kernels INTERFACE)
target_include_directories(rdna4_kernels INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

option(RDNA4_BUILD_BENCHMARKS "Build silicon verification and benchmark suites" ON)
set(RDNA4_GPU_TARGET "gfx1200" CACHE STRING "AMD RDNA 4 offload architecture (gfx1200 or gfx1201)")

if(RDNA4_BUILD_BENCHMARKS)
    find_program(HIPCC_BIN hipcc REQUIRED)

    function(add_rdna4_bench target_name src_file)
        add_custom_target(${target_name} ALL
            COMMAND ${HIPCC_BIN} -O3 -std=c++17
                --offload-arch=${RDNA4_GPU_TARGET}
                -I${CMAKE_CURRENT_SOURCE_DIR}/include
                -Rpass-analysis=kernel-resource-usage
                ${CMAKE_CURRENT_SOURCE_DIR}/${src_file}
                -o ${CMAKE_CURRENT_BINARY_DIR}/${target_name}
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            COMMENT "Building ${target_name} for ${RDNA4_GPU_TARGET} (with spill analysis)"
        )
    endfunction()

    add_rdna4_bench(bench_all_fusions      benchmarks/bench_all_fusions.cpp)
    add_rdna4_bench(bench_advanced_fusions benchmarks/bench_advanced_fusions.cpp)
    add_rdna4_bench(bench_quant_accuracy   benchmarks/bench_quant_accuracy.cpp)
    add_rdna4_bench(bench_sage_attention   benchmarks/bench_sage_attention.cpp)
    add_rdna4_bench(bench_qkv_sage_e2e     benchmarks/bench_qkv_sage_e2e.cpp)
    add_rdna4_bench(bench_flash_decoding   benchmarks/bench_flash_decoding.cpp)
    add_rdna4_bench(bench_deepgemm_fusions benchmarks/bench_deepgemm_fusions.cpp)
    add_rdna4_bench(bench_gemv_decode      benchmarks/bench_gemv_decode.cpp)
    add_rdna4_bench(bench_vae_groupnorm    benchmarks/bench_vae_groupnorm.cpp)
    add_rdna4_bench(bench_inkling2_moe     benchmarks/bench_inkling2_moe.cpp)
endif()
