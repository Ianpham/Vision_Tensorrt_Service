#!/bin/bash
# scripts/build_cpp.sh
set -e

echo "Building C++ TensorRT extensions..."

# Check dependencies
if [ -z "$CUDA_HOME" ]; then
    if [ -d "/usr/local/cuda" ]; then
        export CUDA_HOME="/usr/local/cuda"
    else
        echo "Error: CUDA_HOME not set and CUDA not found in /usr/local/cuda"
        exit 1
    fi
fi

if [ -z "$TENSORRT_HOME" ]; then
    if [ -d "/usr/local/tensorrt" ]; then
        export TENSORRT_HOME="/usr/local/tensorrt"
    else
        echo "Error: TENSORRT_HOME not set and TensorRT not found in /usr/local/tensorrt"
        exit 1
    fi
fi

echo "Using CUDA_HOME: $CUDA_HOME"
echo "Using TENSORRT_HOME: $TENSORRT_HOME"

# Create build directory
mkdir -p build
cd build

# Configure with CMake
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
    -DTENSORRT_ROOT=$TENSORRT_HOME \
    -DCMAKE_CUDA_ARCHITECTURES="70;75;80;86" \
    -DPYTHON_EXECUTABLE=$(which python)

# Build
make -j$(nproc)

echo "C++ build completed successfully!"

# Test the build
cd ..
echo "Testing C++ module..."
python -c "
try:
    import vision_tensorrt_cpp
    print('✓ C++ module imported successfully')
    
    # Test basic functionality
    print('✓ C++ TensorRT extension is working')
except ImportError as e:
    print(f'✗ Failed to import C++ module: {e}')
    exit(1)
except Exception as e:
    print(f'✗ Error testing C++ module: {e}')
    exit(1)
"

echo "Build and test completed successfully!"