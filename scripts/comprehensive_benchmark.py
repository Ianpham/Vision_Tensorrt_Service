# scripts/comprehensive_benchmark.py
import asyncio
import aiohttp
import time
import statistics
import numpy as np
from typing import List, Dict, Any
import json
import concurrent.futures
from dataclasses import dataclass
import matplotlib.pyplot as plt

@dataclass
class BenchmarkResult:
    test_name: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    avg_response_time: float
    p50_response_time: float
    p95_response_time: float
    p99_response_time: float
    requests_per_second: float
    error_rate: float
    test_duration: float

class ComprehensiveBenchmark:
    def __init__(self, base_url: str = "http://localhost:8080"):
        self.base_url = base_url
        self.results = []
    
    async def single_request_test(self, session: aiohttp.ClientSession, image_path: str) -> tuple:
        """Single request test"""
        start_time = time.time()
        
        try:
            with open(image_path, 'rb') as f:
                data = aiohttp.FormData()
                data.add_field('file', f, filename='test.jpg')
                
                async with session.post(f"{self.base_url}/predict", data=data) as response:
                    await response.json()
                    end_time = time.time()
                    return end_time - start_time, response.status == 200
        except Exception as e:
            return time.time() - start_time, False
    
    async def run_concurrent_test(self, 
                                concurrent_users: int, 
                                requests_per_user: int,
                                image_path: str) -> BenchmarkResult:
        """Run concurrent load test"""
        
        async def user_session():
            async with aiohttp.ClientSession() as session:
                results = []
                for _ in range(requests_per_user):
                    result = await self.single_request_test(session, image_path)
                    results.append(result)
                return results
        
        # Run concurrent users
        test_start = time.time()
        
        tasks = [user_session() for _ in range(concurrent_users)]
        all_results = await asyncio.gather(*tasks)
        
        test_end = time.time()
        
        # Flatten results
        response_times = []
        successful_count = 0
        failed_count = 0
        
        for user_results in all_results:
            for response_time, success in user_results:
                response_times.append(response_time)
                if success:
                    successful_count += 1
                else:
                    failed_count += 1
        
        # Calculate metrics
        total_requests = successful_count + failed_count
        test_duration = test_end - test_start
        
        return BenchmarkResult(
            test_name=f"Concurrent_{concurrent_users}users_{requests_per_user}req",
            total_requests=total_requests,
            successful_requests=successful_count,
            failed_requests=failed_count,
            avg_response_time=statistics.mean(response_times),
            p50_response_time=statistics.median(response_times),
            p95_response_time=sorted(response_times)[int(0.95 * len(response_times))],
            p99_response_time=sorted(response_times)[int(0.99 * len(response_times))],
            requests_per_second=total_requests / test_duration,
            error_rate=failed_count / total_requests,
            test_duration=test_duration
        )
    
    async def run_scaling_test(self, image_path: str) -> List[BenchmarkResult]:
        """Test performance scaling with different concurrent loads"""
        scaling_tests = [
            (1, 50),    # 1 user, 50 requests
            (5, 20),    # 5 users, 20 requests each
            (10, 10),   # 10 users, 10 requests each
            (20, 5),    # 20 users, 5 requests each
            (50, 2),    # 50 users, 2 requests each
        ]
        
        results = []
        for concurrent_users, requests_per_user in scaling_tests:
            print(f"Running test: {concurrent_users} users, {requests_per_user} requests each")
            result = await self.run_concurrent_test(concurrent_users, requests_per_user, image_path)
            results.append(result)
            print(f"  Results: {result.requests_per_second:.2f} RPS, {result.avg_response_time:.3f}s avg")
            
            # Wait between tests
            await asyncio.sleep(2)
        
        return results
    
    def generate_performance_report(self, results: List[BenchmarkResult]) -> Dict[str, Any]:
        """Generate comprehensive performance report"""
        report = {
            'timestamp': time.time(),
            'test_results': [
                {
                    'test_name': r.test_name,
                    'requests_per_second': r.requests_per_second,
                    'avg_response_time': r.avg_response_time,
                    'p95_response_time': r.p95_response_time,
                    'p99_response_time': r.p99_response_time,
                    'error_rate': r.error_rate,
                    'successful_requests': r.successful_requests
                }
                for r in results
            ]
        }
        
        # Performance analysis
        max_rps = max(r.requests_per_second for r in results)
        optimal_config = max(results, key=lambda r: r.requests_per_second)
        
        report['performance_analysis'] = {
            'max_throughput_rps': max_rps,
            'optimal_configuration': optimal_config.test_name,
            'optimal_avg_latency': optimal_config.avg_response_time,
            'optimal_p95_latency': optimal_config.p95_response_time,
            'performance_issues': []
        }
        
        # Identify performance issues
        for result in results:
            if result.error_rate > 0.05:  # 5% error rate threshold
                report['performance_analysis']['performance_issues'].append({
                    'test': result.test_name,
                    'issue': 'high_error_rate',
                    'value': result.error_rate,
                    'recommendation': 'investigate_error_causes'
                })
            
            if result.p95_response_time > 0.5:  # 500ms P95 threshold
                report['performance_analysis']['performance_issues'].append({
                    'test': result.test_name,
                    'issue': 'high_p95_latency',
                    'value': result.p95_response_time,
                    'recommendation': 'optimize_inference_pipeline'
                })
        
        return report
    
    def create_performance_charts(self, results: List[BenchmarkResult]):
        """Create performance visualization charts"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        test_names = [r.test_name for r in results]
        
        # Throughput chart
        rps_values = [r.requests_per_second for r in results]
        ax1.bar(test_names, rps_values)
        ax1.set_title('Requests Per Second')
        ax1.set_ylabel('RPS')
        ax1.tick_params(axis='x', rotation=45)
        
        # Latency chart
        avg_latencies = [r.avg_response_time * 1000 for r in results]  # Convert to ms
        p95_latencies = [r.p95_response_time * 1000 for r in results]
        
        x = np.arange(len(test_names))
        width = 0.35
        
        ax2.bar(x - width/2, avg_latencies, width, label='Average')
        ax2.bar(x + width/2, p95_latencies, width, label='P95')
        ax2.set_title('Response Time')
        ax2.set_ylabel('Time (ms)')
        ax2.set_xticks(x)
        ax2.set_xticklabels(test_names, rotation=45)
        ax2.legend()
        
        # Error rate chart
        error_rates = [r.error_rate * 100 for r in results]  # Convert to percentage
        ax3.bar(test_names, error_rates)
        ax3.set_title('Error Rate')
        ax3.set_ylabel('Error Rate (%)')
        ax3.tick_params(axis='x', rotation=45)
        
        # Efficiency chart (RPS vs Latency)
        ax4.scatter(avg_latencies, rps_values)
        ax4.set_xlabel('Average Latency (ms)')
        ax4.set_ylabel('Requests Per Second')
        ax4.set_title('Throughput vs Latency')
        
        for i, test_name in enumerate(test_names):
            ax4.annotate(test_name, (avg_latencies[i], rps_values[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('performance_report.png', dpi=300, bbox_inches='tight')
        plt.show()

async def main():
    """Run comprehensive benchmark"""
    benchmark = ComprehensiveBenchmark()
    
    # Run scaling tests
    results = await benchmark.run_scaling_test("test_image.jpg")
    
    # Generate report
    report = benchmark.generate_performance_report(results)
    
    # Save report
    with open('performance_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    # Create charts
    benchmark.create_performance_charts(results)
    
    print("Benchmark completed! Check performance_report.json and performance_report.png")
    print(f"Max throughput: {report['performance_analysis']['max_throughput_rps']:.2f} RPS")
    print(f"Optimal configuration: {report['performance_analysis']['optimal_configuration']}")

if __name__ == "__main__":
    asyncio.run(main())