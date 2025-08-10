from pybind11.setup_helpers import Pybind11Extension, build_ext
from pybind11.setup_helpers import ParallelCompile

from setuptools import setup, Extension, find_packages

import pybind11

import os
import subprocess


#check cuda

def find_cuda():
    cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if cuda_home is None:
        for path in ['/usr/local/cuda', 'opt/cuda']:
            if os.path.exists(path):
                cuda_home = path
                break

    
    if cuda_home is None:
        raise RuntimeError("CUDA not found")
    
    return cuda_home

def find_tensorrt():
    tensorrt_home = os.environ.get('TENSORRT_HOME')
    if tensorrt_home is None:
        # Try common locations
        for path in ['/usr/local/tensorrt', '/opt/tensorrt']:
            if os.path.exists(path):
                tensorrt_home = path
                break
    
    if tensorrt_home is None:
        raise RuntimeError("TensorRT not found")
    
    return tensorrt_home

try:
    cuda_home = find_cuda()
    tensorrt_home = find_tensorrt()
    
    # Define the extension module
    ext_modules = [
        Pybind11Extension(
            "vision_tensorrt_cpp",
            [
                "src/cpp/bindings/python_bindings.cpp",
                "src/cpp/core/tensorrt_engine.cpp",
                "src/cpp/core/context_pool.cpp",
                "src/cpp/inference/batch_processor.cpp",
            ],
            include_dirs=[
                "src/cpp",
                f"{tensorrt_home}/include",
                f"{cuda_home}/include",
            ],
            libraries=["nvinfer", "nvinfer_plugin", "cudart", "cublas", "curand"],
            library_dirs=[
                f"{tensorrt_home}/lib",
                f"{cuda_home}/lib64",
            ],
            language='c++',
            cxx_std=17,
        ),
    ]
    
    # Parallel compilation
    ParallelCompile("NPY_NUM_BUILD_JOBS", needs_recompile=lambda: True).install()
    
    setup(
        name="vision_tensorrt_service",
            version="2.0.0",
       author="AI Engineering Team",
       author_email="ai-team@company.com",
       description="High-performance TensorRT vision inference service",
       long_description=open("README.md").read(),
       long_description_content_type="text/markdown",
       packages=find_packages(),
       ext_modules=ext_modules,
       cmdclass={"build_ext": build_ext},
       zip_safe=False,
       python_requires=">=3.8",
       install_requires=[
           "fastapi>=0.104.1",
           "uvicorn[standard]>=0.24.0",
           "numpy>=1.24.3",
           "opencv-python>=4.8.1.78",
           "pillow>=10.0.1",
           "albumentations>=1.3.1",
           "pycuda>=2023.1",
           "python-multipart>=0.0.6",
           "psutil>=5.9.0",
           "pynvml>=11.5.0",
       ],
       extras_require={
           "dev": [
               "pytest>=7.0.0",
               "pytest-asyncio>=0.21.0",
               "pytest-benchmark>=4.0.0",
               "matplotlib>=3.7.0",
               "jupyter>=1.0.0",
           ]
       },
       classifiers=[
           "Development Status :: 4 - Beta",
           "Intended Audience :: Developers",
           "License :: OSI Approved :: MIT License",
           "Programming Language :: Python :: 3",
           "Programming Language :: Python :: 3.8",
           "Programming Language :: Python :: 3.9",
           "Programming Language :: Python :: 3.10",
           "Programming Language :: Python :: 3.11",
           "Programming Language :: C++",
           "Topic :: Scientific/Engineering :: Artificial Intelligence",
       ],
   )

except RuntimeError as e:
   print(f"Warning: {e}")
   print("Building without C++ extensions - Python-only mode")
   
   # Fallback to Python-only installation
   setup(
       name="vision_tensorrt_service",
       version="2.0.0",
       author="AI Engineering Team",
       author_email="ai-team@company.com",
       description="TensorRT vision inference service (Python-only)",
       packages=find_packages(),
       python_requires=">=3.8",
       install_requires=[
           "fastapi>=0.104.1",
           "uvicorn[standard]>=0.24.0",
           "numpy>=1.24.3",
           "opencv-python>=4.8.1.78",
           "pillow>=10.0.1",
           "albumentations>=1.3.1",
           "pycuda>=2023.1",
           "python-multipart>=0.0.6",
           "psutil>=5.9.0",
           "pynvml>=11.5.0",
       ],
   )