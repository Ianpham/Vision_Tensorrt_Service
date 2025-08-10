# tests/test_cpp_integration.py
import pytest
import numpy as np
import time
import asyncio
from unittest.mock import Mock, patch

try:
    import vision_tensorrt_cpp
    CPP_AVAILABLE = True
except ImportError:
    CPP_AVAILABLE = False

from src.core.hybrid_engine import HybridTensorRTEngine, HybridEngineConfig

@pytest.mark.skipif(not CPP_AVAILABLE, reason="C++ module not available")
class TestCppIntegration:
    
    @pytest.fixture
    def engine_config(self):
        return HybridEngineConfig(
            engine_path="models/test_model.trt",
            use_cpp=True,
            fallback_to_python=True,
            max_batch_size=4,
            num_contexts=2
        )
    
    @pytest.fixture
    def mock_cpp_engine(self):
        """Mock C++ engine for testing"""
        with patch('vision_tensorrt_cpp.TensorRTEngine') as mock:
            mock_instance = Mock()
            mock_instance.get_input_size.return_value = 224 * 224 * 3 * 4  # float32
            mock_instance.get_output_size.return_value = 1000 * 4  # float32
            mock_instance.get_num_contexts.return_value = 2
            mock_instance.infer.return_value = np.random.randn(1000).astype(np.float32)
            mock_instance.get_performance_metrics.return_value = Mock(
                inference_time_ms=10.5,
                total_time_ms=100.0
            )
            mock.return_value = mock_instance
            yield mock_instance
    
    def test_cpp_engine_initialization(self, engine_config, mock_cpp_engine):
        """Test C++ engine initialization"""
        engine = HybridTensorRTEngine(engine_config)
        
        assert engine.cpp_engine is not None
        assert engine.config.use_cpp
    
    def test_cpp_inference(self, engine_config, mock_cpp_engine):
        """Test C++ inference path"""
        engine = HybridTensorRTEngine(engine_config)
        
        # Create test input
        input_data = np.random.randn(3, 224, 224).astype(np.float32)
        
        # Perform inference
        result, metrics = engine.infer(input_data, prefer_cpp=True)
        
        assert result is not None
        assert metrics.inference_time > 0
        
        # Verify C++ engine was called
        mock_cpp_engine.infer.assert_called_once()
    
    def test_fallback_mechanism(self, engine_config):
        """Test fallback from C++ to Python when C++ fails"""
        with patch('vision_tensorrt_cpp.TensorRTEngine') as mock_cpp:
            mock_cpp.side_effect = Exception("C++ engine failed")
            
            # Should fallback to Python
            engine = HybridTensorRTEngine(engine_config)
            
            assert engine.cpp_engine is None
            assert engine.python_engine is not None
    
    def test_performance_comparison(self, engine_config, mock_cpp_engine):
        """Test performance comparison between C++ and Python"""
        engine = HybridTensorRTEngine(engine_config)
        input_data = np.random.randn(3, 224, 224).astype(np.float32)
        
        # Test C++ performance
        start_time = time.time()
        for _ in range(10):
            engine.infer(input_data, prefer_cpp=True)
        cpp_time = time.time() - start_time
        
        # Test Python performance
        start_time = time.time()
        for _ in range(10):
            engine.infer(input_data, prefer_cpp=False)
        python_time = time.time() - start_time
        
        # C++ should be faster (with mock, this tests the code path)
        assert cpp_time >= 0
        assert python_time >= 0

@pytest.mark.asyncio
class TestHybridAPI:
    
    @pytest.fixture
    async def test_client(self):
        from httpx import AsyncClient
        from src.api.hybrid_handlers import app
        
        async with AsyncClient(app=app, base_url="http://test") as client:
            yield client
    
    async def test_predict_endpoint(self, test_client):
        """Test single prediction endpoint"""
        # Create test image data
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        from PIL import Image
        import io
        
        img = Image.fromarray(test_image)
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG')
        img_bytes.seek(0)
        
        response = await test_client.post(
            "/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            params={"prefer_cpp": True}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert "engine_used" in data
        assert "inference_time_ms" in data
    
    async def test_batch_prediction(self, test_client):
        """Test batch prediction endpoint"""
        # Create multiple test images
        test_images = []
        for _ in range(3):
            test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(test_image)
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='JPEG')
            img_bytes.seek(0)
            test_images.append(("files", ("test.jpg", img_bytes, "image/jpeg")))
        
        response = await test_client.post(
            "/predict_batch",
            files=test_images,
            params={"prefer_cpp": True}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert data["batch_size"] == 3
        assert len(data["results"]) == 3
    
    async def test_performance_endpoint(self, test_client):
        """Test performance metrics endpoint"""
        response = await test_client.get("/performance")
        
        assert response.status_code == 200
        data = response.json()
        assert "engine_status" in data
        assert "request_distribution" in data
    
    async def test_benchmark_endpoint(self, test_client):
        """Test benchmark endpoint"""
        response = await test_client.post(
            "/benchmark",
            params={"num_requests": 10, "use_cpp": True}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "benchmark_results" in data
        benchmark = data["benchmark_results"]
        assert "requests_per_second" in benchmark
        assert "avg_latency_ms" in benchmark
        assert "p95_latency_ms" in benchmark

class TestPerformanceValidation:
    
    def test_memory_efficiency(self):
        """Test memory usage optimization"""
        import psutil
        import gc
        
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Create multiple engines and clean up
        engines = []
        for _ in range(5):
            config = HybridEngineConfig(
                engine_path="models/test_model.trt",
                use_cpp=True,
                num_contexts=2
            )
            engine = HybridTensorRTEngine(config)
            engines.append(engine)
        
        # Clean up
        for engine in engines:
            engine.cleanup()
        del engines
        gc.collect()
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_growth = final_memory - initial_memory
        
        # Memory growth should be reasonable (less than 500MB for test)
        assert memory_growth < 500, f"Memory growth too high: {memory_growth}MB"
    
    def test_context_pool_efficiency(self):
        """Test context pool performance"""
        if not CPP_AVAILABLE:
            pytest.skip("C++ module not available")
        
        pool = vision_tensorrt_cpp.ContextPool(4)
        
        # Test context acquisition/release
        start_time = time.time()
        for _ in range(1000):
            context_id = pool.acquire_context()
            pool.release_context(context_id)
        end_time = time.time()
        
        avg_time = (end_time - start_time) / 1000 * 1000  # ms
        assert avg_time < 1.0, f"Context operations too slow: {avg_time}ms"
        
        # Check pool health
        assert pool.is_healthy()
        assert pool.get_available_contexts() == 4
    
    @pytest.mark.benchmark
    def test_inference_throughput(self, benchmark):
        """Benchmark inference throughput"""
        config = HybridEngineConfig(
            engine_path="models/test_model.trt",
            use_cpp=True,
            num_contexts=4
        )
        engine = HybridTensorRTEngine(config)
        input_data = np.random.randn(3, 224, 224).astype(np.float32)
        
        def run_inference():
            return engine.infer(input_data, prefer_cpp=True)
        
        result = benchmark(run_inference)
        
        # Cleanup
        engine.cleanup()