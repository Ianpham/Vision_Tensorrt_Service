#!/bin/bash
# scripts/validate_phase3.sh

echo "=== PHASE 3 VALIDATION ==="

# Check if service is running
if ! curl -f http://localhost:8080/health >/dev/null 2>&1; then
    echo "Error: Service not running on port 8080"
    echo "Please start the service first:"
    echo "python -m uvicorn src.api.hybrid_handlers:app --host 0.0.0.0 --port 8080"
    exit 1
fi

echo "✓ Service is running"

# Check engine status
echo "Checking engine status..."
ENGINE_STATUS=$(curl -s http://localhost:8080/engine_status)
echo "Engine Status: $ENGINE_STATUS"

CPP_AVAILABLE=$(echo $ENGINE_STATUS | jq -r '.cpp_available // false')
if [ "$CPP_AVAILABLE" = "true" ]; then
    echo "✓ C++ engine is available"
else
    echo "⚠ C++ engine not available - using Python fallback"
fi

# Run performance comparison
echo "Running performance comparison..."
python3 -c "
import requests
import json

# Test C++ performance
print('Testing C++ performance...')
response = requests.post('http://localhost:8080/benchmark', 
                        params={'num_requests': 100, 'use_cpp': True})
if response.status_code == 200:
    cpp_results = response.json()['benchmark_results']
    print(f'C++ Results: {cpp_results[\"requests_per_second\"]:.2f} RPS, {cpp_results[\"avg_latency_ms\"]:.2f}ms avg')
else:
    print(f'C++ test failed: {response.status_code}')

# Test Python performance
print('Testing Python performance...')
response = requests.post('http://localhost:8080/benchmark', 
                        params={'num_requests': 100, 'use_cpp': False})
if response.status_code == 200:
    python_results = response.json()['benchmark_results']
    print(f'Python Results: {python_results[\"requests_per_second\"]:.2f} RPS, {python_results[\"avg_latency_ms\"]:.2f}ms avg')
    
    # Calculate improvement
    if 'cpp_results' in locals():
        throughput_improvement = cpp_results['requests_per_second'] / python_results['requests_per_second']
        latency_improvement = python_results['avg_latency_ms'] / cpp_results['avg_latency_ms']
        print(f'\\n=== PERFORMANCE IMPROVEMENT ===')
        print(f'Throughput: {throughput_improvement:.2f}x faster')
        print(f'Latency: {latency_improvement:.2f}x faster')
        
        if throughput_improvement > 2.0:
            print('🚀 Excellent performance improvement!')
        elif throughput_improvement > 1.5:
            print('✅ Good performance improvement')
        else:
            print('⚠️ Modest improvement - consider further optimization')
else:
    print(f'Python test failed: {response.status_code}')
"

echo "=== VALIDATION COMPLETE ==="