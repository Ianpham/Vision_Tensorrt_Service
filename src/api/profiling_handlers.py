# src/api/profiling_handlers.py
from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import HTMLResponse
import json
from typing import Dict, Any
import time

profiling_router = APIRouter(prefix="/profiling", tags=["profiling"])

@profiling_router.get("/dashboard")
async def profiling_dashboard():
    """Real-time profiling dashboard"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>TensorRT Performance Dashboard</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            .metric-card { 
                border: 1px solid #ddd; 
                padding: 15px; 
                margin: 10px; 
                border-radius: 5px;
                display: inline-block;
                width: 300px;
                vertical-align: top;
            }
            .bottleneck-high { background-color: #ffebee; }
            .bottleneck-medium { background-color: #fff3e0; }
            .bottleneck-low { background-color: #e8f5e8; }
        </style>
    </head>
    <body>
        <h1>TensorRT Performance Dashboard</h1>
        
        <div id="metrics-container"></div>
        <div id="bottleneck-analysis"></div>
        <div id="optimization-recommendations"></div>
        
        <script>
            async function updateDashboard() {
                try {
                    const response = await fetch('/profiling/analysis');
                    const data = await response.json();
                    
                    // Update metrics
                    updateMetrics(data);
                    updateBottleneckAnalysis(data.analysis);
                    updateRecommendations(data.recommendations);
                    
                } catch (error) {
                    console.error('Error updating dashboard:', error);
                }
            }
            
            function updateMetrics(data) {
                const container = document.getElementById('metrics-container');
                const analysis = data.analysis;
                
                if (analysis.time_distribution) {
                    const timeDistribution = analysis.time_distribution;
                    
                    const pieData = [{
                        values: [
                            timeDistribution.preprocessing_pct,
                            timeDistribution.inference_pct,
                            timeDistribution.postprocessing_pct,
                            timeDistribution.context_wait_pct
                        ],
                        labels: ['Preprocessing', 'Inference', 'Postprocessing', 'Context Wait'],
                        type: 'pie'
                    }];
                    
                    const layout = {
                        title: 'Time Distribution',
                        height: 400,
                        width: 500
                    };
                    
                    Plotly.newPlot('time-distribution', pieData, layout);
                }
            }
            
            function updateBottleneckAnalysis(analysis) {
                const container = document.getElementById('bottleneck-analysis');
                const primary = analysis.primary_bottleneck;
                
                let severityClass = 'bottleneck-low';
                if (primary.percentage > 50) severityClass = 'bottleneck-high';
                else if (primary.percentage > 30) severityClass = 'bottleneck-medium';
                
                container.innerHTML = `
                    <div class="metric-card ${severityClass}">
                        <h3>Primary Bottleneck</h3>
                        <p><strong>Component:</strong> ${primary.component}</p>
                        <p><strong>Percentage:</strong> ${primary.percentage.toFixed(1)}%</p>
                        <h4>Average Times (ms):</h4>
                        <ul>
                            <li>Preprocessing: ${primary.avg_time_ms.preprocessing.toFixed(2)}ms</li>
                            <li>Inference: ${primary.avg_time_ms.inference.toFixed(2)}ms</li>
                            <li>Postprocessing: ${primary.avg_time_ms.postprocessing.toFixed(2)}ms</li>
                            <li>Context Wait: ${primary.avg_time_ms.context_wait.toFixed(2)}ms</li>
                        </ul>
                    </div>
                `;
            }
            
            function updateRecommendations(recommendations) {
                const container = document.getElementById('optimization-recommendations');
                
                if (recommendations && recommendations.length > 0) {
                    let html = '<h3>Optimization Recommendations</h3>';
                    
                    recommendations.forEach(rec => {
                        const priorityClass = rec.priority === 'high' ? 'bottleneck-high' : 'bottleneck-medium';
                        html += `
                            <div class="metric-card ${priorityClass}">
                                <h4>Priority: ${rec.priority.toUpperCase()}</h4>
                                <p><strong>Component:</strong> ${rec.component}</p>
                                <p><strong>Action:</strong> ${rec.action}</p>
                                <p><strong>Description:</strong> ${rec.description}</p>
                                <p><strong>Expected Improvement:</strong> ${rec.expected_improvement}</p>
                            </div>
                        `;
                    });
                    
                    container.innerHTML = html;
                } else {
                    container.innerHTML = '<h3>No optimization recommendations at this time</h3>';
                }
            }
            
            // Add time distribution chart placeholder
            document.getElementById('metrics-container').innerHTML = '<div id="time-distribution"></div>';
            
            // Update dashboard every 5 seconds
            updateDashboard();
            setInterval(updateDashboard, 5000);
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@profiling_router.get("/analysis")
async def get_profiling_analysis():
    """Get detailed profiling analysis"""
    global engine
    return engine.get_optimization_report()

@profiling_router.get("/export")
async def export_profiling_data():
    """Export profiling data for analysis"""
    global engine
    report = engine.get_optimization_report()
    
    # Add raw metrics for deeper analysis
    with engine.profiler.lock:
        raw_metrics = [
            {
                'timestamp': m.timestamp,
                'request_id': m.request_id,
                'preprocessing_time': m.preprocessing_time,
                'inference_time': m.inference_time,
                'postprocessing_time': m.postprocessing_time,
                'total_time': m.total_time,
                'context_wait_time': m.context_wait_time,
                'gpu_utilization': m.gpu_utilization,
                'gpu_memory_mb': m.gpu_memory_mb
            }
            for m in list(engine.profiler.metrics)
        ]
    
    return {
        'report': report,
        'raw_metrics': raw_metrics,
        'export_timestamp': time.time()
    }