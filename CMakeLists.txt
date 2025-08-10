# CMakeLists.txt (root)
cmake_minimum_required(VERSION 3.18)
project(VisionTensorRTService LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Set CUDA paths explicitly
set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES "/usr/local/cuda-12.6/include")
set(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda-12.6")

# Find packages
find_package(CUDAToolkit REQUIRED)
find_package(PkgConfig REQUIRED)

# TensorRT
execute_process(
    COMMAND python3 -c "import tensorrt; import os; print(os.path.dirname(tensorrt.__file__))"
    OUTPUT_VARIABLE TENSORRT_PYTHON_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h 
    HINTS 
    /usr/include/x86_64-linux-gnu
    /usr/local/include
    /usr/include
    ${TENSORRT_PYTHON_DIR}/include
)

find_library(TENSORRT_LIBRARY nvinfer 
    HINTS 
    /usr/lib/x86_64-linux-gnu
    /usr/local/lib
    /usr/lib
    ${TENSORRT_PYTHON_DIR}
)

find_library(TENSORRT_RUNTIME_LIBRARY nvinfer_plugin 
    HINTS 
    /usr/lib/x86_64-linux-gnu
    /usr/local/lib
    /usr/lib
    ${TENSORRT_PYTHON_DIR}
)

if(NOT TENSORRT_INCLUDE_DIR)
    message(FATAL_ERROR "TensorRT headers not found!")
endif()

if(NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR "TensorRT library not found!")
endif()

message(STATUS "CUDA Include Dir: ${CUDAToolkit_INCLUDE_DIRS}")
message(STATUS "CUDA Toolkit Root: ${CUDAToolkit_ROOT}")
message(STATUS "TensorRT Include Dir: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT Library: ${TENSORRT_LIBRARY}")

# Python and pybind11
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 REQUIRED)

# Global include directories
include_directories(${TENSORRT_INCLUDE_DIR})
include_directories(${CUDAToolkit_INCLUDE_DIRS})
include_directories(/usr/local/cuda-12.6/include)

# Add subdirectory
add_subdirectory(src/cpp)
