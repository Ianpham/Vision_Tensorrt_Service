# scripts/deploy_phase3.py
import subprocess
import time
import requests
import json
import argparse
from typing import Dict, Any

class Phase3Deployer:
    def __init__(self, build_cpp: bool = True):
        self.build_cpp = build_cpp
        self.service_url = "http://localhost:8080"
    
    def deploy(self) -> Dict[str, Any]:
        """Deploy Phase 3 hybrid service"""
        
        print("=== PHASE 3 DEPLOYMENT ===")
        
        # Step 1: Build C++ extensions
        if self.build_cpp:
            print("Step 1: Building C++ extensions...")
            self._build_cpp()
        else:
            print("Step 1: Skipping C++ build...")
        
        # Step 2: Install Python package
        print("Step 2: Installing Python package...")
        self._install_package()
        
        # Step 3: Start service
        print("Step 3: Starting hybrid service...")
        self._start_service()
        
        # Step 4: Validate deployment
        print("Step 4: Validating deployment...")
        validation_results = self._validate_deployment()
        
        # Step 5: Performance comparison
        print("Step 5: Running performance comparison...")
        performance_results = self._performance_comparison()
        
        # Step 6: Generate deployment report
        report = self._generate_deployment_report(validation_results, performance_results)
        
        print("=== DEPLOYMENT COMPLETED ===")
        return report
    
    def _build_cpp(self):
        """Build C++ extensions"""
        try:
            result = subprocess.run(
                ["bash", "scripts/build_cpp.sh"],
                capture_output=True,
                text=True,
                check=True
            )
            print("✓ C++ build successful")
        except subprocess.CalledProcessError as e:
            print(f"✗ C++ build failed: {e}")
            print(f"stdout: {e.stdout}")
            print(f"stderr: {e.stderr}")
            raise
    
    def _install_package(self):
        """Install Python package"""
        try:
            result = subprocess.run(
                ["pip", "install", "-e", "."],
                capture_output=True,
                text=True,
                check=True
            )
            print("✓ Package installation successful")
        except subprocess.CalledProcessError as e:
            print(f"✗ Package installation failed: {e}")
            raise
    
    def _start_service(self):
        """Start the hybrid service"""
        # Note: In production, you'd use a proper process manager
        print("Starting service... (you'll need to start manually for this demo)")
        print("Run: python -m uvicorn src.api.hybrid_handlers:app --host 0.0.0.0 --port 8080")
        
        # Wait for service to be ready
        max_attempts = 30
        for attempt in range(max_attempts):
            try:
                response = requests.get(f"{self.service_url}/health", timeout=2)
                if response.status_code == 200:
                    print("✓ Service is ready")
                    return
            except:
                pass
            
            time.sleep(2)
            print(f"Waiting for service... ({attempt + 1}/{max_attempts})")
        
        raise RuntimeError("Service failed to start")
    
    def _validate_deployment(self) -> Dict[str, Any]:
        """Validate deployment functionality"""
        validation_results = {
            "engine_status": {},
            "basic_functionality": {},
            "error_handling": {}
        }
        
        # Check engine status
        try:
            response = requests.get(f"{self.service_url}/engine_status")
            validation_results["engine_status"] = response.json()
            print(f"✓ Engine status: {validation_results['engine_status']}")
        except Exception as e:
            print(f"✗ Engine status check failed: {e}")
            validation_results["engine_status"]["error"] = str(e)
        
        # Test basic functionality
        try:
            # Create dummy image for testing
            import numpy as np
            from PIL import Image
            import io
            
            test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(test_image)
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='JPEG')
            img_bytes.seek(0)
            
            # Test single prediction
            files = {"file": ("test.jpg", img_bytes, "image/jpeg")}
            response = requests.post(f"{self.service_url}/predict", files=files)
            
            if response.status_code == 200:
                result = response.json()
                validation_results["basic_functionality"]["single_prediction"] = {
                    "status": "success",
                    "engine_used": result.get("engine_used"),
                    "inference_time_ms": result.get("inference_time_ms")
                }
                print(f"✓ Single prediction: {result.get('engine_used')} engine")
            else:
                validation_results["basic_functionality"]["single_prediction"] = {
                    "status": "failed",
                    "error": response.text
                }
                print(f"✗ Single prediction failed: {response.status_code}")
                
        except Exception as e:
            print(f"✗ Basic functionality test failed: {e}")
            validation_results["basic_functionality"]["error"] = str(e)
        
        return validation_results
    
    def _performance_comparison(self) -> Dict[str, Any]:
        """Compare C++ vs Python performance"""
        comparison_results = {
            "cpp_performance": {},
            "python_performance": {},
            "improvement_ratio": {}
        }
        
        # Test C++ performance
        try:
            response = requests.post(
                f"{self.service_url}/benchmark",
                params={"num_requests": 50, "use_cpp": True}
            )
            if response.status_code == 200:
                comparison_results["cpp_performance"] = response.json()["benchmark_results"]
                print(f"✓ C++ benchmark: {comparison_results['cpp_performance']['requests_per_second']:.2f} RPS")
        except Exception as e:
            print(f"✗ C++ benchmark failed: {e}")
            comparison_results["cpp_performance"]["error"] = str(e)
        
        # Test Python performance
        try:
            response = requests.post(
                f"{self.service_url}/benchmark",
                params={"num_requests": 50, "use_cpp": False}
            )
            if response.status_code == 200:
                comparison_results["python_performance"] = response.json()["benchmark_results"]
                print(f"✓ Python benchmark: {comparison_results['python_performance']['requests_per_second']:.2f} RPS")
        except Exception as e:
            print(f"✗ Python benchmark failed: {e}")
            comparison_results["python_performance"]["error"] = str(e)
        
        # Calculate improvement ratios
        if ("error" not in comparison_results["cpp_performance"] and 
            "error" not in comparison_results["python_performance"]):
            
            cpp_rps = comparison_results["cpp_performance"]["requests_per_second"]
            python_rps = comparison_results["python_performance"]["requests_per_second"]
            cpp_latency = comparison_results["cpp_performance"]["avg_latency_ms"]
            python_latency = comparison_results["python_performance"]["avg_latency_ms"]
            
            comparison_results["improvement_ratio"] = {
                "throughput_improvement": cpp_rps / python_rps if python_rps > 0 else 0,
                "latency_improvement": python_latency / cpp_latency if cpp_latency > 0 else 0
            }
            
            print(f"✓ Performance improvement: {comparison_results['improvement_ratio']['throughput_improvement']:.2f}x throughput")
            print(f"✓ Latency improvement: {comparison_results['improvement_ratio']['latency_improvement']:.2f}x faster")
        
        return comparison_results
    
    def _generate_deployment_report(self, validation_results: Dict[str, Any], 
                                  performance_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive deployment report"""
        
        report = {
            "timestamp": time.time(),
            "phase": "Phase 3 - C++ Optimization",
            "deployment_status": "success",
            "validation_results": validation_results,
            "performance_results": performance_results,
            "summary": {},
            "recommendations": []
        }
        
        # Analyze results
        cpp_available = validation_results.get("engine_status", {}).get("cpp_available", False)
        
        if cpp_available:
            improvement = performance_results.get("improvement_ratio", {})
            throughput_gain = improvement.get("throughput_improvement", 1.0)
            latency_gain = improvement.get("latency_improvement", 1.0)
            
            report["summary"] = {
                "cpp_optimization_successful": True,
                "throughput_improvement": f"{throughput_gain:.2f}x",
                "latency_improvement": f"{latency_gain:.2f}x",
                "recommendation": "C++ optimization successful - deploy to production"
            }
            
            if throughput_gain > 2.0:
                report["recommendations"].append({
                    "type": "success",
                    "message": "Excellent performance improvement achieved",
                    "action": "Deploy to production immediately"
                })
            elif throughput_gain > 1.5:
                report["recommendations"].append({
                    "type": "success",
                    "message": "Good performance improvement",
                    "action": "Deploy to production after additional testing"
                })
            else:
                report["recommendations"].append({
                    "type": "warning",
                    "message": "Modest performance improvement",
                    "action": "Consider additional optimizations"
                })
        else:
            report["summary"] = {
                "cpp_optimization_successful": False,
                "fallback_to_python": True,
                "recommendation": "Review C++ build and dependencies"
            }
            
            report["recommendations"].append({
                "type": "error",
                "message": "C++ engine not available",
                "action": "Debug C++ build process and dependencies"
            })
        
        # Save report
        with open("phase3_deployment_report.json", "w") as f:
            json.dump(report, f, indent=2)
        
        return report

def main():
    parser = argparse.ArgumentParser(description='Deploy Phase 3 Hybrid Service')
    parser.add_argument('--skip-cpp', action='store_true', 
                       help='Skip C++ build (testing only)')
    
    args = parser.parse_args()
    
    deployer = Phase3Deployer(build_cpp=not args.skip_cpp)
    
    try:
        report = deployer.deploy()
        
        print("\n=== DEPLOYMENT SUMMARY ===")
        print(f"Status: {report['deployment_status']}")
        print(f"C++ Available: {report['validation_results'].get('engine_status', {}).get('cpp_available', False)}")
        
        if "improvement_ratio" in report["performance_results"]:
            improvement = report["performance_results"]["improvement_ratio"]
            print(f"Throughput Improvement: {improvement['throughput_improvement']:.2f}x")
            print(f"Latency Improvement: {improvement['latency_improvement']:.2f}x")
        
        print(f"\nDetailed report saved to: phase3_deployment_report.json")
        
    except Exception as e:
        print(f"Deployment failed: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())