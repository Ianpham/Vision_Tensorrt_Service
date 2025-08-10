import numpy
import time
import threading

from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass

import queue
import logging

try:
    import vison_tensorrt_cpp
    CPP_AVAILABLE = True

except ImportError:
    CPP_AVAILABLE = False
    logging.warning("C++ TensorRT module not available, falling back to Python")

from .engine import ProductionTensorRTEngine
from ..utils.advanced_profiler import AdvancedProfiler, DetailedMetrics

@dataclass

class HybridEngineCongig:
    engine_path: str
    use_cpp: bool = True
    fallback_to_python: bool = True
    max_batch_size: int = 16
    max_contexts: int = 4
    batch_timeout_ms: int = 10
    num_workers: int = 2

class HybridTensorEngine:
    """ Hybrid engine that uses C++ for performace-critical paths and pythons for flexitity"""

    def __init__(self, config: HybridEngineCongig):
        self.conig = config
        self.logger = logging.getLogger(__name__)
        self.profiler = AdvancedProfiler()


        #initilize engines
        self.cpp_engine = None
        self.python_engine = None
        self.batch_processor = None

        self._initialize_engines()

        # performance tracking

        self.cpp_requests = 0
        self.python_requests = 0
        self.total_request = 0
        self.lock = threading.Lock()

    def _initialize_engines(self):
        """Initialize C++ and/or Python engines based on configuration"""
        
        if self.config.use_cpp and CPP_AVAILABLE:
            try:
                self.logger.info("Initializing C++ TensorRT engine...")
                self.cpp_engine = vision_tensorrt_cpp.TensorRTEngine(
                    self.config.engine_path,
                    self.config.num_contexts
                )
                
                # Initialize batch processor for high-throughput scenarios
                self.batch_processor = vision_tensorrt_cpp.BatchProcessor(
                    self.config.engine_path,
                    self.config.max_batch_size,
                    self.config.batch_timeout_ms,
                    self.config.num_workers
                )
                self.batch_processor.start()
                
                self.logger.info("C++ TensorRT engine initialized successfully")
                
            except Exception as e:
                self.logger.error(f"Failed to initialize C++ engine: {e}")
                if not self.config.fallback_to_python:
                    raise
                self.cpp_engine = None
        
        if (self.cpp_engine is None and self.config.fallback_to_python) or not self.config.use_cpp:
            try:
                self.logger.info("Initializing Python TensorRT engine...")
                self.python_engine = ProductionTensorRTEngine(
                    self.config.engine_path,
                    self.config.max_batch_size,
                    self.config.num_contexts
                )
                self.logger.info("Python TensorRT engine initialized successfully")
                
            except Exception as e:
                self.logger.error(f"Failed to initialize Python engine: {e}")
                raise
    
    def infer(self, input_data: np.ndarray, 
              prefer_cpp: bool = True,
              request_id: str = None) -> tuple:
        """
        Perform inference with automatic fallback
        
        Args:
            input_data: Input tensor data
            prefer_cpp: Whether to prefer C++ engine
            request_id: Optional request ID for tracking
            
        Returns:
            Tuple of (result, metrics)
        """
        start_time = time.time()
        
        # Choose engine
        use_cpp = prefer_cpp and self.cpp_engine is not None
        
        try:
            if use_cpp:
                result, metrics = self._infer_cpp(input_data, request_id)
                with self.lock:
                    self.cpp_requests += 1
            else:
                result, metrics = self._infer_python(input_data, request_id)
                with self.lock:
                    self.python_requests += 1
                    
        except Exception as e:
            self.logger.error(f"Inference failed with {'C++' if use_cpp else 'Python'} engine: {e}")
            
            # Fallback if C++ fails
            if use_cpp and self.python_engine is not None:
                self.logger.info("Falling back to Python engine")
                result, metrics = self._infer_python(input_data, request_id)
                with self.lock:
                    self.python_requests += 1
            else:
                raise
        
        with self.lock:
            self.total_requests += 1
        
        return result, metrics
    
    def _infer_cpp(self, input_data: np.ndarray, request_id: str) -> tuple:
        """Perform inference using C++ engine"""
        start_time = time.time()
        
        # Ensure input is contiguous and correct dtype
        if not input_data.flags['C_CONTIGUOUS']:
            input_data = np.ascontiguousarray(input_data)
        if input_data.dtype != np.float32:
            input_data = input_data.astype(np.float32)
        
        # Flatten input for C++ engine
        flattened_input = input_data.flatten()
        
        # C++ inference
        inference_start = time.time()
        result = self.cpp_engine.infer(flattened_input)
        inference_time = time.time() - inference_start
        
        total_time = time.time() - start_time
        
        # Create metrics
        metrics = DetailedMetrics(
            timestamp=time.time(),
            request_id=request_id or "cpp_inference",
            preprocessing_time=0.001,  # Minimal preprocessing in C++
            inference_time=inference_time,
            postprocessing_time=0.001,  # Minimal postprocessing
            total_time=total_time,
            memory_usage_mb=0,  # TODO: Add memory tracking
            gpu_utilization=0,   # TODO: Add GPU tracking
            gpu_memory_mb=0,
            batch_size=1,
            input_size=input_data.shape,
            context_wait_time=0  # TODO: Add context wait tracking
        )
        
        return result, metrics
    
    def _infer_python(self, input_data: np.ndarray, request_id: str) -> tuple:
        """Perform inference using Python engine"""
        # Use existing Python engine implementation
        result = self.python_engine.infer(input_data)
        
        # Convert to metrics format
        metrics = DetailedMetrics(
            timestamp=time.time(),
            request_id=request_id or "python_inference",
            preprocessing_time=result.preprocessing_time,
            inference_time=result.inference_time,
            postprocessing_time=result.postprocessing_time,
            total_time=result.inference_time + result.preprocessing_time + result.postprocessing_time,
            memory_usage_mb=0,
            gpu_utilization=0,
            gpu_memory_mb=0,
            batch_size=result.predictions.shape[0] if len(result.predictions.shape) > 1 else 1,
            input_size=input_data.shape,
            context_wait_time=0
        )
        
        return result.predictions, metrics
    
    def batch_infer(self, input_batch: List[np.ndarray], 
                   prefer_cpp: bool = True) -> List[tuple]:
        """
        Perform batch inference
        
        Args:
            input_batch: List of input tensors
            prefer_cpp: Whether to prefer C++ engine
            
        Returns:
            List of (result, metrics) tuples
        """
        if prefer_cpp and self.batch_processor is not None:
            return self._batch_infer_cpp(input_batch)
        else:
            return self._batch_infer_python(input_batch)
    
    def _batch_infer_cpp(self, input_batch: List[np.ndarray]) -> List[tuple]:
        """Batch inference using C++ batch processor"""
        results = []
        
        for input_data in input_batch:
            # Prepare input
            if not input_data.flags['C_CONTIGUOUS']:
                input_data = np.ascontiguousarray(input_data)
            if input_data.dtype != np.float32:
                input_data = input_data.astype(np.float32)
            
            flattened_input = input_data.flatten()
            
            # Submit to batch processor
            start_time = time.time()
            result = self.batch_processor.submit_inference(flattened_input.tolist())
            total_time = time.time() - start_time
            
            # Create metrics (simplified for batch processing)
            metrics = DetailedMetrics(
                timestamp=time.time(),
                request_id=f"cpp_batch_{len(results)}",
                preprocessing_time=0.001,
                inference_time=total_time * 0.9,  # Estimate
                postprocessing_time=0.001,
                total_time=total_time,
                memory_usage_mb=0,
                gpu_utilization=0,
                gpu_memory_mb=0,
                batch_size=len(input_batch),
                input_size=input_data.shape,
                context_wait_time=total_time * 0.1  # Estimate
            )
            
            results.append((np.array(result), metrics))
        
        return results
    
    def _batch_infer_python(self, input_batch: List[np.ndarray]) -> List[tuple]:
        """Batch inference using Python engine"""
        results = self.python_engine.batch_infer(input_batch)
        
        processed_results = []
        for i, result in enumerate(results):
            metrics = DetailedMetrics(
                timestamp=time.time(),
                request_id=f"python_batch_{i}",
                preprocessing_time=result.preprocessing_time,
                inference_time=result.inference_time,
                postprocessing_time=result.postprocessing_time,
                total_time=result.inference_time + result.preprocessing_time + result.postprocessing_time,
                memory_usage_mb=0,
                gpu_utilization=0,
                gpu_memory_mb=0,
                batch_size=len(input_batch),
                input_size=input_batch[i].shape,
                context_wait_time=0
            )
            processed_results.append((result.predictions, metrics))
        
        return processed_results
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary"""
        with self.lock:
            total = self.total_requests
            cpp_pct = (self.cpp_requests / total * 100) if total > 0 else 0
            python_pct = (self.python_requests / total * 100) if total > 0 else 0
        
        summary = {
            'engine_status': {
                'cpp_available': self.cpp_engine is not None,
                'python_available': self.python_engine is not None,
                'batch_processor_available': self.batch_processor is not None
            },
            'request_distribution': {
                'total_requests': total,
                'cpp_requests': self.cpp_requests,
                'python_requests': self.python_requests,
                'cpp_percentage': cpp_pct,
                'python_percentage': python_pct
            }
        }
        
        # Add C++ metrics if available
        if self.cpp_engine is not None:
            cpp_metrics = self.cpp_engine.get_performance_metrics()
            summary['cpp_metrics'] = {
                'avg_inference_time_ms': cpp_metrics.inference_time_ms,
                'total_time_ms': cpp_metrics.total_time_ms
            }
        
        # Add batch processor metrics if available
        if self.batch_processor is not None:
            batch_metrics = self.batch_processor.get_metrics()
            summary['batch_metrics'] = {
                'avg_batch_size': batch_metrics.avg_batch_size,
                'avg_processing_time_ms': batch_metrics.avg_processing_time_ms,
                'requests_per_second': batch_metrics.requests_per_second,
                'batches_per_second': batch_metrics.batches_per_second
            }
        
        return summary
    
    def cleanup(self):
        """Clean up resources"""
        if self.batch_processor is not None:
            self.batch_processor.stop()
        
        # C++ engines will be cleaned up automatically
        # Python engine cleanup is handled by its destructor