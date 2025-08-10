# src/api/handlers.py
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from typing import List
import asyncio
import io
from PIL import Image
import uvicorn

from ..core.engine import ProductionTensorRTEngine
from ..core.preprocessor import ImagePreprocessor
from ..utils.profiler import PerformanceProfiler

app = FastAPI(title="Vision TensorRT Service", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
engine = None
preprocessor = None
profiler = None

@app.on_event("startup")
async def startup_event():
    global engine, preprocessor, profiler
    
    # Initialize components
    engine = ProductionTensorRTEngine("models/vision_model.trt")
    preprocessor = ImagePreprocessor()
    profiler = PerformanceProfiler()
    
    print("TensorRT Vision Service started successfully!")

@app.post("/predict")
async def predict_single(file: UploadFile = File(...)):
    """Single image prediction"""
    try:
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        image_array = np.array(image)
        
        # Preprocess
        processed_input = preprocessor.preprocess(image_array)
        
        # Inference
        result = engine.infer(processed_input)
        
        # Log performance
        profiler.log_inference(result.inference_time)
        
        return {
            "predictions": result.predictions.tolist(),
            "inference_time": result.inference_time,
            "preprocessing_time": result.preprocessing_time
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict_batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """Batch prediction"""
    try:
        # Read all images
        images = []
        for file in files:
            image_data = await file.read()
            image = Image.open(io.BytesIO(image_data))
            images.append(np.array(image))
        
        # Preprocess batch
        processed_batch = preprocessor.preprocess_batch(images)
        
        # Batch inference
        results = engine.batch_infer([processed_batch[i] for i in range(len(processed_batch))])
        
        # Format response
        response = []
        for i, result in enumerate(results):
            response.append({
                "image_id": i,
                "predictions": result.predictions.tolist(),
                "inference_time": result.inference_time
            })
        
        return {"results": response}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def get_metrics():
    """Get performance metrics"""
    engine_metrics = engine.get_metrics()
    profiler_metrics = profiler.get_metrics()
    
    return {
        "engine_metrics": engine_metrics,
        "profiler_metrics": profiler_metrics
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "vision-tensorrt"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)