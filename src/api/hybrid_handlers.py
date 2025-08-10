from fastapi import FastAPI, HTTPException, File, UploadFile, Query
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import numpy as np

from typing import List, Optional

import asyncio
import io
from PIL import Image
import time

from ..core.hybrid_engine import HybridTensorRTEngine, HybridEngineConfig
from ..core.preprocessor import ImagePreprocessor


app = FastAPI(title="Hybrid Vision TensorRT Service", version="2.0.0")

hybrid_engine = None
preprossor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup code
    global hybrid_engine, preprocessor
    
    # Initialize hybrid engine
    config = HybridEngineConfig(
        engine_path="model/vision_model.trt",
        use_cpp=True,
        fallback_to_python=True,
        max_batch_size=16,
        num_contexts=4,
        batch_timeout_ms=10,
        num_workers=2,
    )
    hybrid_engine = HybridTensorRTEngine(config)
    preprocessor = ImagePreprocessor()
    
    print("Hybrid engine and preprocessor initialized!")
    
    yield  # App runs here
    
    # Shutdown code (optional - cleanup resources)
    if hybrid_engine:
        # Add any cleanup code for your engine if needed
        # hybrid_engine.cleanup() or similar
        pass
    print("App shutdown complete!")

    print("Hybrid TensorRT Vision service started sucessfully!")

@app.post("/predict")

async def predict_single(file: UploadFile = File(...),
                         prefer_cpp: bool = Query(True, description= "Prefer C++ engine"))
    """Single image prediction with engine selections"""

    try:
        start_time = time.time()

        #read and preprocessing iamge
        image_data = await file.read()

        image = Image.open(io.BytesIO(image_data))

        image_array = np.array(image)

        processed_input = preprocessor.preprocess(image_array)

        # inference
        result, metrics = hybrid_engine.infer(
            processed_input,
            prefer_cpp = prefer_cpp,
            request_id = f"single_{int(time.time()*1000)}"
        )

        total_time = time.time() - start_time

        return {
            "predictions": result.tolist() if hasattr(result, 'tolist') else result,
            "engine_used": "cpp" if prefer_cpp and hybrid_engine.cpp_engine else "python",
            "total_time_ms": total_time * 1000,
            "preprocssing_time_ms": metrics.preprossing_time * 1000
        }
    
    except Exception as e:
        raise HTTPException(status_code= 500, details = str(e))
    

@app.post("/predict_batch")

async def predict_batch(files: List[UploadFile] = File(...),
                        prefer_cpp: bool = Query(True, description= "Prefer C++ engine")):
    """ Bathc predictiosn with optimized preprocessing"""

    try:
        start_time = time.time()
        # read all image
        images = []
        for file in files:
            image_data = await file.read()
            image = Image.open(io.BytesIO(image_data))
            images.append(np.array(image))

        # process batch
        processed_batch = []
        for image in images:
            processed_batch.append(preprocessor.preprocess(image))

        # batch inference
        results = hybrid_engine.batch_infer(processed_batch, prefer_cpp = prefer_cpp)

        total_time = time.time() - start_time

        # format response

        response = {
            "results" : [],
            "batch_size" : len(files),
            "total_time_ms" : total_time * 1000,
            "engined_used" : "cpp" if prefer_cpp and hybrid_engine.batch_processor else "python"
        }

        for i,  (result, metrics) in enumerate(results):
            response["results"].append({
                "image_id": i,
                "predictions": result.tolist() if hasattr(result, 'tolist') else result,
                "inference_time": metrics.inference_time * 1000
            })

        return response

    except Exception as e:
        raise HTTPException(status_code= 500, details = str(e))


@app.get("/performance")

async def get_performance_metrics():
    """get comprehensive performance metrics"""
    return hybrid_engine.get_performance_summary()

@app.get("/engine_status")
async def get_engine_status():
    """ get engine availability status"""
    summary = hybrid_engine.get_performance_summary()
    return summary['engine_status']


@app.post("/benhmark")
async def run_benhmark(num_requests: int = Query(100, description= "number of request"),
                       use_cpp: bool = Query(True, description= "Use c +_+ engine")):
    """ run performance benchmark"""
    dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype = np.uint8)
    processed_input = preprocessor.preprocess(dummy_image)

    for _ in range(10):
        hybrid_engine.infer(processed_input, prefer_cpp = use_cpp)

    # benchmark
    start_time = time.time()
    inference_time = []

    for i in range(num_requests):
        request_start = time.time()
        result, metrics = hybrid_engine.infer(
            processed_input,
            prefer_cpp = use_cpp,
            request_id = f"benmark_{i}"
        )

        request_time = time.tim() - request_start

        inference_time.append(request_time)

    total_time = time.time() - start_time

        # calculate statistics

    avg_time = sum(inference_time) / len(inference_time)

    sorted_time = sorted(inference_time)

    p95_time = sorted_time[int(0.95 * len(sorted_time))]
    p99_time = sorted_time[int(0.99 * sorted_time)]

    return {
            "benchmark_results": {
        "num_requests": num_requests,
        "total_time_s": total_time,
        "requests_per_second": num_requests / total_time,
        "avg_latency_ms": avg_time * 1000,
        "p95_latency_ms": p95_time * 1000,
        "p99_latency_ms": p99_time * 1000,
        "engine_used": "cpp" if use_cpp and hybrid_engine.cpp_engine else "python"
    
    }

    }

@app.on_event("shutdown")
async def shutdown_event():
    """clean up resources on shutdown"""
    if hybrid_engine:
        hybrid_engine.cleanup()


    