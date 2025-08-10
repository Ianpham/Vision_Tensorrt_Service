# src/core/engine.py
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import queue
import threading
import time
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import logging

@dataclass
class InferenceResult:
    predictions: np.ndarray
    inference_time: float
    preprocessing_time: float
    postprocessing_time: float

class MemoryPool:
    def __init__(self, input_shape: tuple, output_shape: tuple):
        self.input_size = np.prod(input_shape) * np.dtype(np.float32).itemsize
        self.output_size = np.prod(output_shape) * np.dtype(np.float32).itemsize
        
        # Allocate pinned memory for faster transfers
        self.h_input = cuda.pagelocked_empty(np.prod(input_shape), dtype=np.float32)
        self.h_output = cuda.pagelocked_empty(np.prod(output_shape), dtype=np.float32)
        
        # GPU memory
        self.d_input = cuda.mem_alloc(self.input_size)
        self.d_output = cuda.mem_alloc(self.output_size)
        
        # CUDA stream for async operations
        self.stream = cuda.Stream()

class ProductionTensorRTEngine:
    def __init__(self, 
                 engine_path: str, 
                 max_batch_size: int = 16,
                 num_contexts: int = 4):
        
        self.logger = logging.getLogger(__name__)
        self.max_batch_size = max_batch_size
        
        # Initialize TensorRT
        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.trt_logger)
        
        # Load engine
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        
        # Create multiple contexts for thread safety
        self.contexts = [self.engine.create_execution_context() 
                        for _ in range(num_contexts)]
        
        # Get input/output shapes
        self.input_shape = self.engine.get_binding_shape(0)
        self.output_shape = self.engine.get_binding_shape(1)
        
        # Memory pools for each context
        self.memory_pools = [MemoryPool(self.input_shape, self.output_shape) 
                           for _ in range(num_contexts)]
        
        # Thread-safe context queue
        self.context_queue = queue.Queue()
        for i, ctx in enumerate(self.contexts):
            self.context_queue.put((i, ctx))
        
        # Performance metrics
        self.inference_count = 0
        self.total_inference_time = 0
        self.lock = threading.Lock()
        
        self.logger.info(f"TensorRT engine loaded: {engine_path}")
        self.logger.info(f"Input shape: {self.input_shape}")
        self.logger.info(f"Output shape: {self.output_shape}")
    
    def infer(self, input_data: np.ndarray) -> InferenceResult:
        """Single inference with timing"""
        start_time = time.time()
        
        # Get context and memory pool
        context_id, context = self.context_queue.get()
        memory_pool = self.memory_pools[context_id]
        
        try:
            # Prepare input
            prep_start = time.time()
            np.copyto(memory_pool.h_input, input_data.ravel())
            prep_time = time.time() - prep_start
            
            # Inference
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
            
            # Post-process
            post_start = time.time()
            result = memory_pool.h_output.copy().reshape(self.output_shape[1:])
            post_time = time.time() - post_start
            
            # Update metrics
            with self.lock:
                self.inference_count += 1
                self.total_inference_time += inf_time
            
            return InferenceResult(
                predictions=result,
                inference_time=inf_time,
                preprocessing_time=prep_time,
                postprocessing_time=post_time
            )
            
        finally:
            # Return context to pool
            self.context_queue.put((context_id, context))
    
    def batch_infer(self, input_batch: List[np.ndarray]) -> List[InferenceResult]:
        """Batch inference for better throughput"""
        results = []
        
        # Process in chunks of max_batch_size
        for i in range(0, len(input_batch), self.max_batch_size):
            batch_chunk = input_batch[i:i + self.max_batch_size]
            
            # Combine batch
            combined_input = np.stack(batch_chunk, axis=0)
            
            # Infer
            result = self.infer(combined_input)
            
            # Split results
            for j in range(len(batch_chunk)):
                individual_result = InferenceResult(
                    predictions=result.predictions[j],
                    inference_time=result.inference_time / len(batch_chunk),
                    preprocessing_time=result.preprocessing_time / len(batch_chunk),
                    postprocessing_time=result.postprocessing_time / len(batch_chunk)
                )
                results.append(individual_result)
        
        return results
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get performance metrics"""
        with self.lock:
            if self.inference_count == 0:
                return {"avg_inference_time": 0, "total_inferences": 0}
            
            return {
                "avg_inference_time": self.total_inference_time / self.inference_count,
                "total_inferences": self.inference_count,
                "contexts_available": self.context_queue.qsize()
            }