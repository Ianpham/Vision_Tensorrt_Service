# src/core/instrumented_engine.py
import time
import uuid
from ..utils.advanced_profiled import AdvancedProfiler, DetailedMetrics

from .engine import ProductionTensorRTEngine
import psutil
import threading

import py

class InstrumentedTensorRTEngine(ProductionTensorRTEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.profiler = AdvancedProfiler()
        self.process = psutil.Process()
    
    def infer(self, input_data, request_id: str = None) -> tuple:
        """Instrumented inference with detailed profiling"""
        if request_id is None:
            request_id = str(uuid.uuid4())
        
        total_start = time.time()
        
        # Context acquisition timing
        context_wait_start = time.time()
        context_id, context = self.context_queue.get()
        context_wait_time = time.time() - context_wait_start
        
        memory_pool = self.memory_pools[context_id]
        
        try:
            # Preprocessing timing
            prep_start = time.time()
            import numpy as np
            np.copyto(memory_pool.h_input, input_data.ravel())
            prep_time = time.time() - prep_start
            
            # Inference timing
            inf_start = time.time()
            
            # Transfer to GPU
            cuda.memcpy_htod_async(memory_pool.d_input, 
                                 memory_pool.h_input, 
                                 memory_pool.stream)
            
            # Execute
            context.execute_async_v2(
                bindings=[int(memory_pool.d_input), int(memory_pool.d_output)],
                stream_handle=memory_pool.stream.handle
            )
            
            # Transfer back
            cuda.memcpy_dtoh_async(memory_pool.h_output, 
                                 memory_pool.d_output, 
                                 memory_pool.stream)
            
            # Synchronize
            memory_pool.stream.synchronize()
            
            inf_time = time.time() - inf_start
            
            # Postprocessing timing
            post_start = time.time()
            result = memory_pool.h_output.copy().reshape(self.output_shape[1:])
            post_time = time.time() - post_start
            
            total_time = time.time() - total_start
            
            # Collect system metrics
            memory_usage = self.process.memory_info().rss / 1024**2  # MB
            
            # Log detailed metrics
            metrics = DetailedMetrics(
                timestamp=time.time(),
                request_id=request_id,
                preprocessing_time=prep_time,
                inference_time=inf_time,
                postprocessing_time=post_time,
                total_time=total_time,
                memory_usage_mb=memory_usage,
                gpu_utilization=self.profiler.current_gpu_util,
                gpu_memory_mb=self.profiler.current_gpu_memory,
                batch_size=1,
                input_size=input_data.shape,
                context_wait_time=context_wait_time
            )
            
            self.profiler.log_detailed_metrics(metrics)
            
            return result, metrics
            
        finally:
            # Return context to pool
            self.context_queue.put((context_id, context))
    
    def get_optimization_report(self):
        """Get optimization recommendations"""
        return self.profiler.generate_optimization_report()