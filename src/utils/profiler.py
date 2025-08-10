import time
import statistics
from collections import deque

from typing import Dict, Any

import threading

class PerformanceProfiler:
    def __init__(self, max_samples: int = 1000):
        self.max_sample = max_samples

        self.inference_times = deque(maxlen= max_samples)
        self.request_count = 0
        self.error_count = 0
        self.lock = threading.Lock()
        self.start_time = time.time()

    
    def log_inference(self, inference_time: float):
        """ Log inference time"""

        with self.lock:
            self.inference_times.append(inference_time)
            self.request_count += 1


    def log_error(self):
        with self.lock:
            self.error_count += 1

    def get_metrics(self) -> Dict[str, any]:

        """Get performances matrics"""
        with self.lock:
            if not self.inference_times:
                return {"status": "no_data"}
            
            times = list(self.inference_times)
            uptime = time.time() - self.start_time

            return {
                "avg_inference_time": statistics.mean(times),
                "median_inference_time": statistics.median(times),
                "p95_inference_time": sorted(times)[int(0.95 * len(times))],
                "p99_inference_time": sorted(times)[int(0.99 * len(times))],
                "min_inference_time": min(times),
                "max_inference_time": max(times),
                "total_requests": self.request_count,
                "error_count": self.error_count,
                "error_rate": self.error_count / self.request_count if self.request_count > 0 else 0,
                "requests_per_second": self.request_count / uptime if uptime > 0 else 0,
                "uptime_seconds": uptime
            }
        
        