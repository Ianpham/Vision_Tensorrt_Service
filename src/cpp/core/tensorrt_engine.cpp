// src/cpp/core/tensorrt_engine.cpp
#include "tensorrt_engine.h"
#include <fstream>
#include <iostream>
#include <cassert>
#include <cstring>

namespace vision_tensorrt {

void TensorRTLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) {
        std::cout << "[TensorRT] " << msg << std::endl;
    }
}

TensorRTEngine::TensorRTEngine(const std::string& engine_path, int num_contexts) {
    if (!load_engine(engine_path)) {
        throw std::runtime_error("Failed to load TensorRT engine");
    }
    
    if (!setup_bindings()) {
        throw std::runtime_error("Failed to setup bindings");
    }
    
    // Create execution contexts
    contexts_.reserve(num_contexts);
    for (int i = 0; i < num_contexts; ++i) {
        auto context = std::unique_ptr<nvinfer1::IExecutionContext>(
            engine_->createExecutionContext()
        );
        if (!context) {
            throw std::runtime_error("Failed to create execution context");
        }
        contexts_.push_back(std::move(context));
    }
    
    if (!allocate_buffers()) {
        throw std::runtime_error("Failed to allocate buffers");
    }
    
    std::cout << "TensorRT Engine initialized successfully" << std::endl;
    std::cout << "  Input dims: ";
    for (int i = 0; i < input_dims_.nbDims; ++i) {
        std::cout << input_dims_.d[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "  Output dims: ";
    for (int i = 0; i < output_dims_.nbDims; ++i) {
        std::cout << output_dims_.d[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "  Contexts: " << num_contexts << std::endl;
}

TensorRTEngine::~TensorRTEngine() {
    cleanup();
}

bool TensorRTEngine::load_engine(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error opening engine file: " << engine_path << std::endl;
        return false;
    }
    
    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();
    
    runtime_ = std::unique_ptr<nvinfer1::IRuntime>(
        nvinfer1::createInferRuntime(logger_)
    );
    if (!runtime_) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return false;
    }
    
    engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
        runtime_->deserializeCudaEngine(engine_data.data(), size)
    );
    if (!engine_) {
        std::cerr << "Failed to deserialize CUDA engine" << std::endl;
        return false;
    }
    
    return true;
}

bool TensorRTEngine::setup_bindings() {
    if (engine_->getNbBindings() != 2) {
        std::cerr << "Engine should have exactly 2 bindings" << std::endl;
        return false;
    }
    
    for (int i = 0; i < engine_->getNbBindings(); ++i) {
        if (engine_->bindingIsInput(i)) {
            input_binding_idx_ = i;
            input_dims_ = engine_->getBindingDimensions(i);
        } else {
            output_binding_idx_ = i;
            output_dims_ = engine_->getBindingDimensions(i);
        }
    }
    
    // Calculate sizes
    input_size_ = 1;
    for (int i = 0; i < input_dims_.nbDims; ++i) {
        input_size_ *= input_dims_.d[i];
    }
    input_size_ *= sizeof(float);
    
    output_size_ = 1;
    for (int i = 0; i < output_dims_.nbDims; ++i) {
        output_size_ *= output_dims_.d[i];
    }
    output_size_ *= sizeof(float);
    
    return true;
}

bool TensorRTEngine::allocate_buffers() {
    device_buffers_.resize(contexts_.size() * 2);  // input + output per context
    host_buffers_.resize(contexts_.size() * 2);
    buffer_sizes_.resize(contexts_.size() * 2);
    streams_.resize(contexts_.size());
    
    for (size_t i = 0; i < contexts_.size(); ++i) {
        // Allocate device memory
        if (cudaMalloc(&device_buffers_[i * 2], input_size_) != cudaSuccess) {
            std::cerr << "Failed to allocate device input buffer" << std::endl;
            return false;
        }
        
        if (cudaMalloc(&device_buffers_[i * 2 + 1], output_size_) != cudaSuccess) {
            std::cerr << "Failed to allocate device output buffer" << std::endl;
            return false;
        }
        
        // Allocate pinned host memory
        if (cudaMallocHost(&host_buffers_[i * 2], input_size_) != cudaSuccess) {
            std::cerr << "Failed to allocate host input buffer" << std::endl;
            return false;
        }
        
        if (cudaMallocHost(&host_buffers_[i * 2 + 1], output_size_) != cudaSuccess) {
            std::cerr << "Failed to allocate host output buffer" << std::endl;
            return false;
        }
        
        buffer_sizes_[i * 2] = input_size_;
        buffer_sizes_[i * 2 + 1] = output_size_;
        
        // Create CUDA stream
        if (cudaStreamCreate(&streams_[i]) != cudaSuccess) {
            std::cerr << "Failed to create CUDA stream" << std::endl;
            return false;
        }
    }
    
    return true;
}

bool TensorRTEngine::infer(const float* input_data, float* output_data, int context_id) {
    if (context_id >= static_cast<int>(contexts_.size())) {
        std::cerr << "Invalid context ID" << std::endl;
        return false;
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Copy input data to host buffer
    std::memcpy(host_buffers_[context_id * 2], input_data, input_size_);
    
    // Transfer to device
    if (cudaMemcpyAsync(device_buffers_[context_id * 2], 
                       host_buffers_[context_id * 2], 
                       input_size_, 
                       cudaMemcpyHostToDevice, 
                       streams_[context_id]) != cudaSuccess) {
        std::cerr << "Failed to copy input to device" << std::endl;
        return false;
    }
    
    // Setup bindings
    void* bindings[] = {
        device_buffers_[context_id * 2],        // input
        device_buffers_[context_id * 2 + 1]     // output
    };
    
    // Execute inference
    if (!contexts_[context_id]->enqueueV2(bindings, streams_[context_id], nullptr)) {
        std::cerr << "Failed to execute inference" << std::endl;
        return false;
    }
    
    // Transfer result back
    if (cudaMemcpyAsync(host_buffers_[context_id * 2 + 1], 
                       device_buffers_[context_id * 2 + 1], 
                       output_size_, 
                       cudaMemcpyDeviceToHost, 
                       streams_[context_id]) != cudaSuccess) {
        std::cerr << "Failed to copy output to host" << std::endl;
        return false;
    }
    
    // Wait for completion
    if (cudaStreamSynchronize(streams_[context_id]) != cudaSuccess) {
        std::cerr << "Failed to synchronize stream" << std::endl;
        return false;
    }
    
    // Copy result to output buffer
    std::memcpy(output_data, host_buffers_[context_id * 2 + 1], output_size_);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
        end_time - start_time
    ).count();
    
    // Update metrics
    total_inferences_.fetch_add(1);
    total_inference_time_.fetch_add(duration / 1000.0);  // Convert to milliseconds
    
    return true;
}

bool TensorRTEngine::infer_async(const float* input_data, float* output_data, 
                                cudaStream_t stream, int context_id) {
    if (context_id >= static_cast<int>(contexts_.size())) {
        return false;
    }
    
    // Use provided stream instead of internal stream
    cudaMemcpyAsync(device_buffers_[context_id * 2], input_data, 
                   input_size_, cudaMemcpyHostToDevice, stream);
    
    void* bindings[] = {
        device_buffers_[context_id * 2],
        device_buffers_[context_id * 2 + 1]
    };
    
    if (!contexts_[context_id]->enqueueV2(bindings, stream, nullptr)) {
        return false;
    }
    
    cudaMemcpyAsync(output_data, device_buffers_[context_id * 2 + 1], 
                   output_size_, cudaMemcpyDeviceToHost, stream);
    
    return true;
}

InferenceMetrics TensorRTEngine::get_performance_metrics() const {
    InferenceMetrics metrics;
    
    uint64_t total_inferences = total_inferences_.load();
    double total_time = total_inference_time_.load();
    
    if (total_inferences > 0) {
        metrics.inference_time_ms = total_time / total_inferences;
    } else {
        metrics.inference_time_ms = 0.0;
    }
    
    metrics.total_time_ms = total_time;
    metrics.batch_size = 1;
    metrics.timestamp = std::chrono::high_resolution_clock::now();
    
    return metrics;
}

void TensorRTEngine::cleanup() {
    // Clean up streams
    for (auto& stream : streams_) {
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }
    
    // Clean up device buffers
    for (auto& buffer : device_buffers_) {
        if (buffer) {
            cudaFree(buffer);
        }
    }
    
    // Clean up host buffers
    for (auto& buffer : host_buffers_) {
        if (buffer) {
            cudaFreeHost(buffer);
        }
    }
}

} // namespace vision_tensorrt