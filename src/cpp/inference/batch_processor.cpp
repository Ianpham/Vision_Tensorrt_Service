// src/cpp/inference/batch_processor.cpp
#include "batch_processor.h"
#include <algorithm>
#include <iostream>

namespace vision_tensorrt {

BatchProcessor::BatchProcessor(const std::string& engine_path, 
                              size_t max_batch_size,
                              std::chrono::milliseconds batch_timeout,
                              int num_workers) 
    : max_batch_size_(max_batch_size), batch_timeout_(batch_timeout),
      running_(false), total_requests_(0), total_batches_(0), 
      total_processing_time_(0.0) {
    
    // Initialize TensorRT engine
    engine_ = std::make_unique<TensorRTEngine>(engine_path, num_workers);
    context_pool_ = std::make_unique<ContextPool>(num_workers);
    
    // Create worker threads
    worker_threads_.reserve(num_workers);
    for (int i = 0; i < num_workers; ++i) {
        worker_threads_.emplace_back(&BatchProcessor::worker_loop, this);
    }
    
    running_ = true;
}

BatchProcessor::~BatchProcessor() {
    stop();
}

std::future<std::vector<float>> BatchProcessor::submit_inference(
    const std::vector<float>& input_data) {
    
    auto request = std::make_unique<BatchRequest>();
    request->input_data = input_data;
    request->timestamp = std::chrono::high_resolution_clock::now();
    request->batch_size = 1;
    
    auto future = request->result_promise.get_future();
    
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        request_queue_.push(std::move(request));
    }
    
    queue_condition_.notify_one();
    total_requests_.fetch_add(1);
    
    return future;
}

void BatchProcessor::worker_loop() {
    while (running_) {
        auto batch = collect_batch();
        
        if (!batch.empty()) {
            process_batch(batch);
        }
    }
}

std::vector<std::unique_ptr<BatchRequest>> BatchProcessor::collect_batch() {
    std::vector<std::unique_ptr<BatchRequest>> batch;
    std::unique_lock<std::mutex> lock(queue_mutex_);
    
    auto timeout_time = std::chrono::steady_clock::now() + batch_timeout_;
    
    while (batch.size() < max_batch_size_ && running_) {
        if (queue_condition_.wait_until(lock, timeout_time, [this] { 
            return !request_queue_.empty() || !running_; 
        })) {
            // Got a request or stopping
            while (!request_queue_.empty() && batch.size() < max_batch_size_) {
                batch.push_back(std::move(request_queue_.front()));
                request_queue_.pop();
            }
            
            if (batch.size() >= max_batch_size_) {
                break;  // Batch is full
            }
        } else {
            // Timeout reached
            break;
        }
    }
    
    return batch;
}

void BatchProcessor::process_batch(std::vector<std::unique_ptr<BatchRequest>>& batch) {
    if (batch.empty()) return;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Acquire context
    int context_id = context_pool_->acquire_context();
    
    try {
        size_t input_size = engine_->get_input_size() / sizeof(float);
        size_t output_size = engine_->get_output_size() / sizeof(float);
        
        // Prepare batch input
        std::vector<float> batch_input(input_size * batch.size());
        std::vector<float> batch_output(output_size * batch.size());
        
        // Copy input data
        for (size_t i = 0; i < batch.size(); ++i) {
            std::copy(batch[i]->input_data.begin(), 
                     batch[i]->input_data.end(),
                     batch_input.begin() + i * input_size);
        }
        
        // Run inference
        bool success = engine_->batch_infer(
            batch_input.data(), 
            batch_output.data(), 
            static_cast<int>(batch.size()),
            context_id
        );
        
        if (success) {
            // Distribute results
            for (size_t i = 0; i < batch.size(); ++i) {
                std::vector<float> result(
                    batch_output.begin() + i * output_size,
                    batch_output.begin() + (i + 1) * output_size
                );
                batch[i]->result_promise.set_value(std::move(result));
            }
        } else {
            // Handle error
            for (auto& request : batch) {
                request->result_promise.set_exception(
                    std::make_exception_ptr(std::runtime_error("Inference failed"))
                );
            }
        }
        
    } catch (const std::exception& e) {
        // Handle exceptions
        for (auto& request : batch) {
            request->result_promise.set_exception(std::current_exception());
        }
    }
    
    // Release context
    context_pool_->release_context(context_id);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto processing_time = std::chrono::duration_cast<std::chrono::microseconds>(
        end_time - start_time
    ).count() / 1000.0;
    
    // Update metrics
    total_batches_.fetch_add(1);
    total_processing_time_.fetch_add(processing_time);
}

BatchProcessor::BatchMetrics BatchProcessor::get_metrics() const {
    BatchMetrics metrics;
    
    uint64_t total_requests = total_requests_.load();
    uint64_t total_batches = total_batches_.load();
    double total_time = total_processing_time_.load();
    
    if (total_batches > 0) {
        metrics.avg_batch_size = static_cast<double>(total_requests) / total_batches;
        metrics.avg_processing_time_ms = total_time / total_batches;
        metrics.batches_per_second = total_batches / (total_time / 1000.0);
    } else {
        metrics.avg_batch_size = 0.0;
        metrics.avg_processing_time_ms = 0.0;
        metrics.batches_per_second = 0.0;
    }
    
    if (total_time > 0) {
        metrics.requests_per_second = total_requests / (total_time / 1000.0);
    } else {
        metrics.requests_per_second = 0.0;
    }
    
    metrics.total_requests = total_requests;
    metrics.total_batches = total_batches;
    
    return metrics;
}

void BatchProcessor::start() {
    running_ = true;
}

void BatchProcessor::stop() {
    running_ = false;
    queue_condition_.notify_all();
    
    for (auto& thread : worker_threads_) {
        if (thread.joinable()) {
            thread.join();
        }
    }
}

} // namespace vision_tensorrt