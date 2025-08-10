// src/cpp/core/context_pool.h
#pragma once

#include "tensorrt_engine.h"
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>

namespace vision_tensorrt {

class ContextPool {
private:
    std::queue<int> available_contexts_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::atomic<int> total_contexts_;
    std::atomic<int> active_contexts_;
    std::atomic<uint64_t> context_acquisitions_;
    std::atomic<double> total_wait_time_;
    
public:
    ContextPool(int num_contexts);
    
    // Context management
    int acquire_context();
    int try_acquire_context();  // Non-blocking
    void release_context(int context_id);
    
    // Pool statistics
    int get_available_contexts() const;
    int get_active_contexts() const;
    double get_avg_wait_time() const;
    
    // Pool health
    bool is_healthy() const;
    void reset_statistics();
};

} // namespace vision_tensorrt