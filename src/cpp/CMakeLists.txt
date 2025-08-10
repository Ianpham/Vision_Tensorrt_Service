# src/cpp/CMakeLists.txt

# Core library sources
set(CORE_SOURCES
    core/tensorrt_engine.cpp
    core/context_pool.cpp
    core/memory_manager.cpp
    inference/batch_processor.cpp
    inference/pipeline_optimizer.cpp
    utils/cuda_utils.cpp
)

set(CORE_HEADERS
    core/tensorrt_engine.h
    core/context_pool.h
    core/memory_manager.h
    inference/batch_processor.h
    inference/pipeline_optimizer.h
    utils/cuda_utils.h
    utils/profiler.h
)

# Create core library
add_library(vision_tensorrt_core STATIC ${CORE_SOURCES} ${CORE_HEADERS})

# Set include directories with explicit CUDA paths
target_include_directories(vision_tensorrt_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TENSORRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    /usr/local/cuda-12.6/include
    /usr/local/cuda/include
)

# Link libraries
target_link_libraries(vision_tensorrt_core PUBLIC
    ${TENSORRT_LIBRARY}
    ${TENSORRT_RUNTIME_LIBRARY}
    CUDA::cudart
    CUDA::cublas
    CUDA::curand
)

# Set CUDA properties
set_property(TARGET vision_tensorrt_core PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET vision_tensorrt_core PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)

# Enable CUDA language for this target
set_property(TARGET vision_tensorrt_core PROPERTY CUDA_STANDARD 17)
set_property(TARGET vision_tensorrt_core PROPERTY CUDA_STANDARD_REQUIRED ON)

# Python bindings
pybind11_add_module(vision_tensorrt_cpp bindings/python_bindings.cpp)

# Include directories for Python module
target_include_directories(vision_tensorrt_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TENSORRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    /usr/local/cuda-12.6/include
    /usr/local/cuda/include
)

target_link_libraries(vision_tensorrt_cpp PRIVATE 
    vision_tensorrt_core
    ${TENSORRT_LIBRARY}
    ${TENSORRT_RUNTIME_LIBRARY}
    CUDA::cudart
)

# Compiler definitions
target_compile_definitions(vision_tensorrt_cpp PRIVATE VERSION_INFO=${PROJECT_VERSION})

# Properties
set_target_properties(vision_tensorrt_cpp PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
