# test_service.py
import requests
import time
import concurrent.futures
from typing import List

def test_single_prediction():
    """Test single image prediction"""
    with open("test_image.jpg", "rb") as f:
        files = {"file": f}
        response = requests.post("http://localhost:8080/predict", files=files)
    
    print(f"Single prediction response: {response.json()}")

def test_batch_prediction():
    """Test batch prediction"""
    files = []
    for i in range(5):
        files.append(("files", open(f"test_image_{i}.jpg", "rb")))
    
    response = requests.post("http://localhost:8080/predict_batch", files=files)
    print(f"Batch prediction response: {response.json()}")

def load_test(num_requests: int = 100):
    """Load test the service"""
    def single_request():
        with open("test_image.jpg", "rb") as f:
            files = {"file": f}
            start = time.time()
            response = requests.post("http://localhost:8080/predict", files=files)
            end = time.time()
            return end - start, response.status_code
    
    # Concurrent requests
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(single_request) for _ in range(num_requests)]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    
    # Analyze results
    times = [r[0] for r in results if r[1] == 200]
    success_rate = len(times) / num_requests
    
    print(f"Load test results:")
    print(f"Success rate: {success_rate:.2%}")
    print(f"Average response time: {sum(times)/len(times):.3f}s")
    print(f"95th percentile: {sorted(times)[int(0.95*len(times))]:.3f}s")

if __name__ == "__main__":
    test_single_prediction()
    test_batch_prediction()
    load_test()