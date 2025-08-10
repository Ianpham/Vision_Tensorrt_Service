// src/cpp/inference/batch_processor.h
#pragma once

#include "../core/tensorrt_engine.h"
#include "../core/context_pool.h"
#include <vector>
#include <memory>
#include <future>
#include <thread>
#include <atomic>

namespace vision_tensorrt {

struct BatchRequest {
    std::vector<float> input_data;
    std::promise<std::vector<float>> result_promise;
    std::chrono::high_resolution_clock::time_point timestamp;
    size_t batch_size;
};

class BatchProcessor {
private:
    std::unique_ptr<TensorRTEngine> engine_;
    std::unique_ptr<ContextPool> context_pool_;
    
    // Batching configuration
    size_t max_batch_size_;
    std::chrono::milliseconds batch_timeout_;
    
    // Processing threads
    std::vector<std::thread> worker_threads_;
    std::atomic<bool> running_;
    
    // Request queue
    std::queue<std::unique_ptr<BatchRequest>> request_queue_;
    std::mutex queue_mutex_;
    std::condition_variable queue_condition_;
    
    // Performance metrics
    std::atomic<uint64_t> total_requests_;
    std::atomic<uint64_t> total_batches_;
    std::atomic<double> total_processing_time_;
    
public:
    BatchProcessor(const std::string& engine_path, 
                   size_t max_batch_size = 16,
                   std::chrono::milliseconds batch_timeout = std::chrono::milliseconds(10),
                   int num_workers = 2);
    
    ~BatchProcessor();
    
    // Inference interface
    std::future<std::vector<float>> submit_inference(const std::vector<float>& input_data);
    
    // Performance monitoring
    struct BatchMetrics {
        double avg_batch_size;
        double avg_processing_time_ms;
        double requests_per_second;
        double batches_per_second;
        uint64_t total_requests;
        uint64_t total_batches;
    };
    
    BatchMetrics get_metrics() const;
    void reset_metrics();
    
    // Control
    void start();
    void stop();
    
private:
    void worker_loop();
    void process_batch(std::vector<std::unique_ptr<BatchRequest>>& batch);
    std::vector<std::unique_ptr<BatchRequest>> collect_batch();
};

} // namespace vision_tensorrt

