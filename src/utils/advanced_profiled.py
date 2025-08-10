# src/utils/advanced_profiler.py
import time
import psutil
import threading
import json
from collections import defaultdict, deque
from typing import Dict, Any, List
import numpy as np
from dataclasses import dataclass, asdict
import pynvml

@dataclass
class DetailedMetrics:
    timestamp: float
    request_id: str
    preprocessing_time: float
    inference_time: float
    postprocessing_time: float
    total_time: float
    memory_usage_mb: float
    gpu_utilization: float
    gpu_memory_mb: float
    batch_size: int
    input_size: tuple
    context_wait_time: float

class AdvancedProfiler:
    def __init__(self, max_samples: int = 5000):
        self.max_samples = max_samples
        self.metrics = deque(maxlen=max_samples)
        self.lock = threading.Lock()
        
        # Initialize NVML for GPU monitoring
        pynvml.nvmlInit()
        self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        
        # Performance counters
        self.bottleneck_analysis = defaultdict(list)
        self.context_wait_times = deque(maxlen=1000)
        
        # Start monitoring thread
        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(target=self._continuous_monitoring)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()
    
    def _continuous_monitoring(self):
        """Continuous GPU and system monitoring"""
        while self.monitoring_active:
            try:
                # GPU metrics
                gpu_util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
                gpu_memory = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
                
                # Store for analysis
                with self.lock:
                    self.current_gpu_util = gpu_util.gpu
                    self.current_gpu_memory = gpu_memory.used / 1024**2  # MB
                    
            except Exception as e:
                print(f"GPU monitoring error: {e}")
            
            time.sleep(0.1)  # 100ms monitoring interval
    
    def log_detailed_metrics(self, metrics: DetailedMetrics):
        """Log detailed performance metrics"""
        with self.lock:
            self.metrics.append(metrics)
            
            # Analyze bottlenecks
            total_time = metrics.total_time
            if metrics.preprocessing_time / total_time > 0.3:
                self.bottleneck_analysis['preprocessing'].append(metrics.preprocessing_time)
            if metrics.inference_time / total_time > 0.5:
                self.bottleneck_analysis['inference'].append(metrics.inference_time)
            if metrics.postprocessing_time / total_time > 0.2:
                self.bottleneck_analysis['postprocessing'].append(metrics.postprocessing_time)
            if metrics.context_wait_time > 0.001:  # 1ms threshold
                self.bottleneck_analysis['context_wait'].append(metrics.context_wait_time)
    
    def get_bottleneck_analysis(self) -> Dict[str, Any]:
        """Analyze performance bottlenecks"""
        with self.lock:
            if not self.metrics:
                return {"status": "no_data"}
            
            analysis = {}
            recent_metrics = list(self.metrics)[-1000:]  # Last 1000 requests
            
            # Time distribution analysis
            total_times = [m.total_time for m in recent_metrics]
            preprocessing_times = [m.preprocessing_time for m in recent_metrics]
            inference_times = [m.inference_time for m in recent_metrics]
            postprocessing_times = [m.postprocessing_time for m in recent_metrics]
            context_wait_times = [m.context_wait_time for m in recent_metrics]
            
            avg_total = np.mean(total_times)
            
            analysis['time_distribution'] = {
                'preprocessing_pct': np.mean(preprocessing_times) / avg_total * 100,
                'inference_pct': np.mean(inference_times) / avg_total * 100,
                'postprocessing_pct': np.mean(postprocessing_times) / avg_total * 100,
                'context_wait_pct': np.mean(context_wait_times) / avg_total * 100
            }
            
            # Identify primary bottleneck
            time_dist = analysis['time_distribution']
            primary_bottleneck = max(time_dist.keys(), key=lambda x: time_dist[x])
            
            analysis['primary_bottleneck'] = {
                'component': primary_bottleneck,
                'percentage': time_dist[primary_bottleneck],
                'avg_time_ms': {
                    'preprocessing': np.mean(preprocessing_times) * 1000,
                    'inference': np.mean(inference_times) * 1000,
                    'postprocessing': np.mean(postprocessing_times) * 1000,
                    'context_wait': np.mean(context_wait_times) * 1000
                }
            }
            
            # Performance thresholds
            analysis['performance_issues'] = []
            if np.mean(context_wait_times) > 0.005:  # 5ms threshold
                analysis['performance_issues'].append({
                    'issue': 'context_contention',
                    'severity': 'high',
                    'avg_wait_time_ms': np.mean(context_wait_times) * 1000,
                    'recommendation': 'increase_context_pool_size'
                })
            
            if np.mean(preprocessing_times) > 0.020:  # 20ms threshold
                analysis['performance_issues'].append({
                    'issue': 'slow_preprocessing',
                    'severity': 'medium',
                    'avg_time_ms': np.mean(preprocessing_times) * 1000,
                    'recommendation': 'optimize_preprocessing_pipeline'
                })
            
            if np.mean(inference_times) > 0.050:  # 50ms threshold for inference
                analysis['performance_issues'].append({
                    'issue': 'slow_inference',
                    'severity': 'high',
                    'avg_time_ms': np.mean(inference_times) * 1000,
                    'recommendation': 'consider_cpp_optimization'
                })
            
            # Resource utilization
            gpu_utils = [m.gpu_utilization for m in recent_metrics]
            gpu_memory = [m.gpu_memory_mb for m in recent_metrics]
            
            analysis['resource_utilization'] = {
                'avg_gpu_utilization': np.mean(gpu_utils),
                'avg_gpu_memory_mb': np.mean(gpu_memory),
                'gpu_utilization_efficiency': 'low' if np.mean(gpu_utils) < 70 else 'good'
            }
            
            return analysis
    
    def generate_optimization_report(self) -> Dict[str, Any]:
        """Generate comprehensive optimization report"""
        bottleneck_analysis = self.get_bottleneck_analysis()
        
        if bottleneck_analysis.get('status') == 'no_data':
            return bottleneck_analysis
        
        report = {
            'timestamp': time.time(),
            'analysis': bottleneck_analysis,
            'recommendations': []
        }
        
        # Generate specific recommendations
        primary_bottleneck = bottleneck_analysis['primary_bottleneck']['component']
        
        if primary_bottleneck == 'inference_pct':
            report['recommendations'].append({
                'priority': 'high',
                'component': 'inference',
                'action': 'cpp_optimization',
                'description': 'Inference is the primary bottleneck. Consider C++ optimization.',
                'expected_improvement': '2-5x speedup'
            })
        
        if primary_bottleneck == 'preprocessing_pct':
            report['recommendations'].append({
                'priority': 'medium',
                'component': 'preprocessing',
                'action': 'optimize_pipeline',
                'description': 'Preprocessing bottleneck. Consider parallel processing or optimized transforms.',
                'expected_improvement': '1.5-3x speedup'
            })
        
        # Check for context contention
        issues = bottleneck_analysis.get('performance_issues', [])
        for issue in issues:
            if issue['issue'] == 'context_contention':
                report['recommendations'].append({
                    'priority': 'high',
                    'component': 'context_management',
                    'action': 'increase_context_pool',
                    'description': 'Context contention detected. Increase context pool size.',
                    'expected_improvement': '20-40% latency reduction'
                })
        
        return report
    
    def stop_monitoring(self):
        """Stop continuous monitoring"""
        self.monitoring_active = False
        self.monitoring_thread.join()