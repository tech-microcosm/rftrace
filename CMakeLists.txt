cmake_minimum_required(VERSION 3.24)
project(rftrace_native VERSION 0.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Project-local Embree 4.4.1 and OptiX 9.1.0 headers fetched by scripts/fetch_third_party.py (ADR-008).
set(RFTRACE_EMBREE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/downloads/embree-4.4.1"
    CACHE PATH "Path to unpacked Embree 4.4.1 SDK"
)
set(RFTRACE_OPTIX_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/downloads/optix-9.1.0"
    CACHE PATH "Path to unpacked OptiX 9.1.0 headers"
)

if(NOT EXISTS "${RFTRACE_EMBREE_DIR}/lib/cmake/embree-4.4.1/embree-config.cmake")
    message(FATAL_ERROR
        "Embree 4.4.1 not found at '${RFTRACE_EMBREE_DIR}'. "
        "Run: .venv\\Scripts\\python.exe scripts\\fetch_third_party.py embree"
    )
endif()
if(NOT EXISTS "${RFTRACE_OPTIX_DIR}/include/optix.h")
    message(FATAL_ERROR
        "OptiX 9.1.0 headers not found at '${RFTRACE_OPTIX_DIR}'. "
        "Run: .venv\\Scripts\\python.exe scripts\\fetch_third_party.py optix"
    )
endif()

list(PREPEND CMAKE_PREFIX_PATH "${RFTRACE_EMBREE_DIR}")
find_package(embree 4.4.1 EXACT REQUIRED CONFIG)
find_package(CUDAToolkit 13.1 REQUIRED)

set(RFTRACE_CUDA_ARCH "89" CACHE STRING "Target NVIDIA SM architecture (ADR-006: sm_89)")

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE _nb_rc
)
if(NOT _nb_rc EQUAL 0)
    message(FATAL_ERROR "Failed to locate nanobind CMake directory via ${Python_EXECUTABLE}")
endif()
find_package(nanobind CONFIG REQUIRED)

# Shared backend-neutral C++ core headers and Python type module (_core).
add_library(rftrace_core INTERFACE)
target_include_directories(rftrace_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src/native")

nanobind_add_module(_core NB_STATIC
    src/native/core/bindings.cpp
)
target_link_libraries(_core PRIVATE rftrace_core)
if(MSVC)
    target_compile_options(_core PRIVATE /W4 /EHsc /fp:precise)
endif()
install(TARGETS _core LIBRARY DESTINATION rftrace)

# Embree backend static library (reusable by tests, benchmarks, and future C++ tools).
add_library(rftrace_embree_core STATIC
    src/native/embree/embree_backend.cpp
)
target_link_libraries(rftrace_embree_core PUBLIC rftrace_core embree)
target_include_directories(rftrace_embree_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/native")
if(MSVC)
    # /fp:precise preserves IEEE NaN/Inf and deterministic FP32 rounding (never /fp:fast).
    target_compile_options(rftrace_embree_core PRIVATE /W4 /WX /EHsc /fp:precise)
else()
    target_compile_options(rftrace_embree_core PRIVATE -Wall -Wextra -Werror)
endif()

# Python extension module rftrace._embree (nanobind, zero-copy NumPy arrays).
nanobind_add_module(_embree NB_STATIC
    src/native/embree/bindings.cpp
)
target_link_libraries(_embree PRIVATE rftrace_embree_core)
if(MSVC)
    target_compile_options(_embree PRIVATE /W4 /EHsc /fp:precise)
endif()

install(TARGETS _embree LIBRARY DESTINATION rftrace)

# ---------------------------------------------------------------------------
# OptiX 9.1 GPU backend (ADR-006, ADR-007, ADR-008)
# Compile device programs to OptiX-IR (no --use_fast_math: preserve IEEE FP32)
# and embed them into the extension so runtime loading needs no external files.
# ---------------------------------------------------------------------------
set(_optix_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${_optix_gen_dir}")

function(rftrace_compile_optix_ir target_var src_file out_name symbol define_macro)
    set(_ir_file "${_optix_gen_dir}/${out_name}.optixir")
    set(_hdr_file "${_optix_gen_dir}/${out_name}_ir.hpp")
    add_custom_command(
        OUTPUT "${_ir_file}"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
            --optix-ir
            "-arch=compute_${RFTRACE_CUDA_ARCH}"
            -std=c++17
            -O3
            "-D${define_macro}=1"
            "-I${RFTRACE_OPTIX_DIR}/include"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/src/native"
            "${src_file}"
            -o "${_ir_file}"
        DEPENDS "${src_file}" "${CMAKE_CURRENT_SOURCE_DIR}/src/native/optix/params.hpp"
        COMMENT "Compiling OptiX-IR ${out_name}.optixir (${define_macro})"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${_hdr_file}"
        COMMAND "${CMAKE_COMMAND}"
            "-DIN_FILE=${_ir_file}"
            "-DOUT_FILE=${_hdr_file}"
            "-DSYMBOL=${symbol}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bin_to_header.cmake"
        DEPENDS "${_ir_file}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bin_to_header.cmake"
        COMMENT "Embedding ${out_name}.optixir into C++ header"
        VERBATIM
    )
    set(${target_var} "${_hdr_file}" PARENT_SCOPE)
endfunction()

rftrace_compile_optix_ir(
    _optix_closest_hdr
    "${CMAKE_CURRENT_SOURCE_DIR}/src/native/optix/optix_programs.cu"
    "optix_closest"
    "OPTIX_CLOSEST_IR"
    "RFTRACE_OPTIX_CLOSEST"
)
rftrace_compile_optix_ir(
    _optix_any_hdr
    "${CMAKE_CURRENT_SOURCE_DIR}/src/native/optix/optix_programs.cu"
    "optix_any"
    "OPTIX_ANY_IR"
    "RFTRACE_OPTIX_ANY"
)

add_library(rftrace_optix_core STATIC
    src/native/optix/optix_backend.cpp
    "${_optix_closest_hdr}"
    "${_optix_any_hdr}"
)
target_link_libraries(rftrace_optix_core PUBLIC rftrace_core CUDA::cudart)
target_include_directories(rftrace_optix_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/native"
    "${RFTRACE_OPTIX_DIR}/include"
    "${_optix_gen_dir}"
)
if(WIN32)
    target_link_libraries(rftrace_optix_core PRIVATE cfgmgr32 advapi32)
endif()
if(MSVC)
    target_compile_options(rftrace_optix_core PRIVATE /W4 /WX /EHsc /fp:precise)
else()
    target_compile_options(rftrace_optix_core PRIVATE -Wall -Wextra -Werror)
endif()

nanobind_add_module(_optix NB_STATIC
    src/native/optix/bindings.cpp
)
target_link_libraries(_optix PRIVATE rftrace_optix_core)
if(MSVC)
    target_compile_options(_optix PRIVATE /W4 /EHsc /fp:precise)
endif()

install(TARGETS _optix LIBRARY DESTINATION rftrace)

# ---------------------------------------------------------------------------
# Custom CUDA BVH traversal backend (M4: per-ray megakernel + wavefront, Embree BVH export + GPU LBVH)
# ---------------------------------------------------------------------------
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES "${RFTRACE_CUDA_ARCH}")

add_library(rftrace_cuda_core STATIC
    src/native/cuda/cuda_backend.cpp
    src/native/cuda/device/kernels.cu
)
target_link_libraries(rftrace_cuda_core PUBLIC rftrace_core embree CUDA::cudart)
target_include_directories(rftrace_cuda_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/native")

nanobind_add_module(_cuda NB_STATIC
    src/native/cuda/bindings.cpp
)
target_link_libraries(_cuda PRIVATE rftrace_cuda_core)

install(TARGETS _cuda LIBRARY DESTINATION rftrace)

# ---------------------------------------------------------------------------
# Vulkan ray-tracing backend (M5: VK_KHR_ray_query + VK_KHR_ray_tracing_pipeline)
# ---------------------------------------------------------------------------
set(RFTRACE_VULKAN_HEADERS_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/downloads/vulkan-headers"
    CACHE PATH "Path to unpacked Vulkan-Headers")
set(RFTRACE_DXC_EXE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/downloads/dxc/bin/x64/dxc.exe"
    CACHE FILEPATH "Path to dxc.exe (DirectX Shader Compiler)")

if(NOT EXISTS "${RFTRACE_VULKAN_HEADERS_DIR}/include/vulkan/vulkan.h")
    message(FATAL_ERROR "Vulkan-Headers not found; run: .venv\\Scripts\\python.exe scripts\\fetch_third_party.py vulkan_headers")
endif()
if(NOT EXISTS "${RFTRACE_DXC_EXE}")
    message(FATAL_ERROR "dxc.exe not found; run: .venv\\Scripts\\python.exe scripts\\fetch_third_party.py dxc")
endif()

set(_vulkan_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/vulkan_generated")
file(MAKE_DIRECTORY "${_vulkan_gen_dir}")

function(rftrace_compile_hlsl target_var src entry type ext out_name symbol)
    set(_spv "${_vulkan_gen_dir}/${out_name}.spv")
    set(_hdr "${_vulkan_gen_dir}/${out_name}_spv.hpp")
    add_custom_command(
        OUTPUT "${_spv}"
        COMMAND "${RFTRACE_DXC_EXE}" -spirv -T ${type} -E ${entry}
                -fspv-target-env=vulkan1.3 -fspv-extension=${ext}
                -Fo "${_spv}" "${src}"
        DEPENDS "${src}"
        COMMENT "Compiling ${out_name}.spv (${entry})"
        VERBATIM)
    add_custom_command(
        OUTPUT "${_hdr}"
        COMMAND "${CMAKE_COMMAND}" "-DIN_FILE=${_spv}" "-DOUT_FILE=${_hdr}"
                "-DSYMBOL=${symbol}" "-DNAMESPACE=rftrace_vulkan"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bin_to_header.cmake"
        DEPENDS "${_spv}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bin_to_header.cmake"
        COMMENT "Embedding ${out_name}.spv into C++ header"
        VERBATIM)
    set(${target_var} "${_hdr}" PARENT_SCOPE)
endfunction()

rftrace_compile_hlsl(_vulkan_rq "${CMAKE_CURRENT_SOURCE_DIR}/src/native/vulkan/shaders/rayquery.hlsl" main cs_6_0 SPV_KHR_ray_query rayquery rayquery_spv)
rftrace_compile_hlsl(_vulkan_rgen "${CMAKE_CURRENT_SOURCE_DIR}/src/native/vulkan/shaders/raytrace.hlsl" rgen lib_6_5 SPV_KHR_ray_tracing raytrace_rgen raytrace_rgen_spv)
rftrace_compile_hlsl(_vulkan_rchit "${CMAKE_CURRENT_SOURCE_DIR}/src/native/vulkan/shaders/raytrace.hlsl" chs lib_6_5 SPV_KHR_ray_tracing raytrace_rchit raytrace_rchit_spv)
rftrace_compile_hlsl(_vulkan_rmiss "${CMAKE_CURRENT_SOURCE_DIR}/src/native/vulkan/shaders/raytrace.hlsl" miss lib_6_5 SPV_KHR_ray_tracing raytrace_rmiss raytrace_rmiss_spv)

add_library(rftrace_vulkan_core STATIC
    src/native/vulkan/vulkan_backend.cpp
    "${_vulkan_rq}"
    "${_vulkan_rgen}"
    "${_vulkan_rchit}"
    "${_vulkan_rmiss}"
)
target_link_libraries(rftrace_vulkan_core PUBLIC rftrace_core)
target_include_directories(rftrace_vulkan_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/native"
    "${RFTRACE_VULKAN_HEADERS_DIR}/include"
    "${_vulkan_gen_dir}")
if(MSVC)
    target_compile_options(rftrace_vulkan_core PRIVATE /W3 /EHsc /fp:precise)
endif()

nanobind_add_module(_vulkan NB_STATIC
    src/native/vulkan/bindings.cpp
)
target_link_libraries(_vulkan PRIVATE rftrace_vulkan_core)
if(MSVC)
    target_compile_options(_vulkan PRIVATE /W3 /EHsc /fp:precise)
endif()

install(TARGETS _vulkan LIBRARY DESTINATION rftrace)
