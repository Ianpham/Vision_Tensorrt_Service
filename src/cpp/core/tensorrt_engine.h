// src/cpp/core/tensorrt_engine.h
#pragma once

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <memory>
#include <vector>
#include <string>
#include <atomic>
#include <chrono>

namespace vision_tensorrt {

struct InferenceMetrics {
    double preprocessing_time_ms;
    double inference_time_ms;
    double postprocessing_time_ms;
    double total_time_ms;
    size_t batch_size;
    std::chrono::high_resolution_clock::time_point timestamp;
};

class TensorRTLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

class TensorRTEngine {
private:
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::vector<std::unique_ptr<nvinfer1::IExecutionContext>> contexts_;
    
    // Memory management
    std::vector<void*> device_buffers_;
    std::vector<void*> host_buffers_;
    std::vector<size_t> buffer_sizes_;
    std::vector<cudaStream_t> streams_;
    
    // Engine properties
    int32_t input_binding_idx_;
    int32_t output_binding_idx_;
    nvinfer1::Dims input_dims_;
    nvinfer1::Dims output_dims_;
    size_t input_size_;
    size_t output_size_;
    
    // Performance tracking
    std::atomic<uint64_t> total_inferences_{0};
    std::atomic<double> total_inference_time_{0.0};
    
    TensorRTLogger logger_;
    
public:
    TensorRTEngine(const std::string& engine_path, int num_contexts = 4);
    ~TensorRTEngine();
    
    // Core inference methods
    bool infer(const float* input_data, float* output_data, int context_id = 0);
    bool batch_infer(const float* input_batch, float* output_batch, 
                     int batch_size, int context_id = 0);
    
    // Asynchronous inference
    bool infer_async(const float* input_data, float* output_data, 
                     cudaStream_t stream, int context_id = 0);
    
    // Memory management
    void* allocate_device_memory(size_t size);
    void* allocate_host_memory(size_t size);
    void free_device_memory(void* ptr);
    void free_host_memory(void* ptr);
    
    // Getters
    const nvinfer1::Dims& get_input_dims() const { return input_dims_; }
    const nvinfer1::Dims& get_output_dims() const { return output_dims_; }
    size_t get_input_size() const { return input_size_; }
    size_t get_output_size() const { return output_size_; }
    int get_num_contexts() const { return static_cast<int>(contexts_.size()); }
    
    // Performance metrics
    InferenceMetrics get_performance_metrics() const;
    void reset_metrics();
    
private:
    bool load_engine(const std::string& engine_path);
    bool setup_bindings();
    bool allocate_buffers();
    void cleanup();
};

} // namespace vision_tensorrt