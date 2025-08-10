// src/cpp/core/context_pool.cpp
#include "context_pool.h"
#include <iostream>

namespace vision_tensorrt {

ContextPool::ContextPool(int num_contexts) 
    : total_contexts_(num_contexts), active_contexts_(0), 
      context_acquisitions_(0), total_wait_time_(0.0) {
    
    for (int i = 0; i < num_contexts; ++i) {
        available_contexts_.push(i);
    }
}

int ContextPool::acquire_context() {
    auto start_time = std::chrono::high_resolution_clock::now();
    
    std::unique_lock<std::mutex> lock(mutex_);
    
    // Wait for available context
    condition_.wait(lock, [this] { return !available_contexts_.empty(); });
    
    int context_id = available_contexts_.front();
    available_contexts_.pop();
    active_contexts_.fetch_add(1);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto wait_time = std::chrono::duration_cast<std::chrono::microseconds>(
        end_time - start_time
    ).count() / 1000.0;  // Convert to milliseconds
    
    context_acquisitions_.fetch_add(1);
    total_wait_time_.fetch_add(wait_time);
    
    return context_id;
}

int ContextPool::try_acquire_context() {
    std::unique_lock<std::mutex> lock(mutex_);
    
    if (available_contexts_.empty()) {
        return -1;  // No context available
    }
    
    int context_id = available_contexts_.front();
    available_contexts_.pop();
    active_contexts_.fetch_add(1);
    
    return context_id;
}

void ContextPool::release_context(int context_id) {
    std::unique_lock<std::mutex> lock(mutex_);
    
    available_contexts_.push(context_id);
    active_contexts_.fetch_sub(1);
    
    condition_.notify_one();
}

int ContextPool::get_available_contexts() const {
    std::unique_lock<std::mutex> lock(mutex_);
    return static_cast<int>(available_contexts_.size());
}

int ContextPool::get_active_contexts() const {
    return active_contexts_.load();
}

double ContextPool::get_avg_wait_time() const {
    uint64_t acquisitions = context_acquisitions_.load();
    if (acquisitions == 0) return 0.0;
    
    return total_wait_time_.load() / acquisitions;
}

bool ContextPool::is_healthy() const {
    return (active_contexts_.load() + get_available_contexts()) == total_contexts_.load();
}

void ContextPool::reset_statistics() {
    context_acquisitions_.store(0);
    total_wait_time_.store(0.0);
}

} // namespace vision_tensorrt