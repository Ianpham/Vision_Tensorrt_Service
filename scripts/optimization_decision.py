# scripts/optimization_decision.py
import json
import time
from typing import Dict, Any, List

class OptimizationDecisionEngine:
    def __init__(self, performance_thresholds: Dict[str, float] = None):
        self.thresholds = performance_thresholds or {
            'max_acceptable_latency_ms': 50,
            'min_throughput_rps': 100,
            'max_error_rate': 0.02,
            'inference_time_threshold_ms': 30,
            'context_wait_threshold_ms': 5
        }
    
    def analyze_optimization_needs(self, 
                                 profiling_report: Dict[str, Any],
                                 benchmark_report: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze if C++ optimization is needed"""
        
        decision = {
            'timestamp': time.time(),
            'cpp_optimization_recommended': False,
            'priority': 'low',
            'reasons': [],
            'components_to_optimize': [],
            'expected_improvements': {},
            'implementation_plan': []
        }
        
        # Analyze profiling data
        analysis = profiling_report.get('analysis', {})
        primary_bottleneck = analysis.get('primary_bottleneck', {})
        
        # Check inference performance
        if primary_bottleneck.get('component') == 'inference_pct':
            inference_time = primary_bottleneck.get('avg_time_ms', {}).get('inference', 0)
            if inference_time > self.thresholds['inference_time_threshold_ms']:
                decision['cpp_optimization_recommended'] = True
                decision['priority'] = 'high'
                decision['reasons'].append({
                    'issue': 'slow_inference',
                    'current_value': inference_time,
                    'threshold': self.thresholds['inference_time_threshold_ms'],
                    'impact': 'high'
                })
                decision['components_to_optimize'].append('inference_engine')
                decision['expected_improvements']['inference'] = '2-5x speedup'
        
        # Check context contention
        context_wait_time = primary_bottleneck.get('avg_time_ms', {}).get('context_wait', 0)
        if context_wait_time > self.thresholds['context_wait_threshold_ms']:
            decision['cpp_optimization_recommended'] = True
            if decision['priority'] == 'low':
                decision['priority'] = 'medium'
            decision['reasons'].append({
                'issue': 'context_contention',
                'current_value': context_wait_time,
                'threshold': self.thresholds['context_wait_threshold_ms'],
                'impact': 'medium'
            })
            decision['components_to_optimize'].append('context_management')
            decision['expected_improvements']['context_management'] = '30-50% latency reduction'
        
        # Analyze benchmark results
        perf_analysis = benchmark_report.get('performance_analysis', {})
        max_rps = perf_analysis.get('max_throughput_rps', 0)
        optimal_latency = perf_analysis.get('optimal_avg_latency', 0)
        
        if max_rps < self.thresholds['min_throughput_rps']:
            decision['cpp_optimization_recommended'] = True
            decision['priority'] = 'high'
            decision['reasons'].append({
                'issue': 'low_throughput',
                'current_value': max_rps,
                'threshold': self.thresholds['min_throughput_rps'],
                'impact': 'high'
            })
            decision['components_to_optimize'].append('full_pipeline')
            decision['expected_improvements']['throughput'] = '2-3x improvement'
        
        if optimal_latency > self.thresholds['max_acceptable_latency_ms'] / 1000:
            decision['cpp_optimization_recommended'] = True
            if decision['priority'] == 'low':
                decision['priority'] = 'medium'
            decision['reasons'].append({
                'issue': 'high_latency',
                'current_value': optimal_latency * 1000,
                'threshold': self.thresholds['max_acceptable_latency_ms'],
                'impact': 'medium'
            })
        
        # Generate implementation plan
        if decision['cpp_optimization_recommended']:
            decision['implementation_plan'] = self._generate_implementation_plan(
                decision['components_to_optimize']
            )
        
        return decision
    
    def _generate_implementation_plan(self, components: List[str]) -> List[Dict[str, Any]]:
        """Generate step-by-step implementation plan"""
        plan = []
        
        if 'inference_engine' in components:
            plan.append({
                'step': 1,
                'component': 'inference_engine',
                'action': 'Create C++ TensorRT wrapper',
                'description': 'Implement core inference engine in C++',
                'files_to_create': [
                    'src/cpp/tensorrt_engine.h',
                    'src/cpp/tensorrt_engine.cpp',
                    'src/cpp/python_binding.cpp'
                ],
                'estimated_effort': 'high',
                'dependencies': ['TensorRT C++ API', 'pybind11']
            })
        
        if 'context_management' in components:
            plan.append({
                'step': 2,
                'component': 'context_management',
                'action': 'Optimize context pool management',
                'description': 'Implement lock-free context pool in C++',
                'files_to_create': [
                    'src/cpp/context_pool.h',
                    'src/cpp/context_pool.cpp'
                ],
                'estimated_effort': 'medium',
                'dependencies': ['atomic operations', 'memory pools']
            })
        
        if 'full_pipeline' in components:
            plan.append({
                'step': 3,
                'component': 'full_pipeline',
                'action': 'Optimize entire inference pipeline',
                'description': 'End-to-end C++ optimization with minimal Python overhead',
                'files_to_create': [
                    'src/cpp/pipeline_optimizer.h',
                    'src/cpp/pipeline_optimizer.cpp',
                    'src/cpp/batch_processor.h',
                    'src/cpp/batch_processor.cpp'
                ],
                'estimated_effort': 'high',
                'dependencies': ['OpenCV C++', 'CUDA runtime']
            })
        
        # Add common steps
        plan.append({
            'step': len(plan) + 1,
            'component': 'build_system',
            'action': 'Setup C++ build system',
            'description': 'Configure CMake and Python extension building',
            'files_to_create': [
                'CMakeLists.txt',
                'setup.py (updated)',
                'src/cpp/CMakeLists.txt'
            ],
            'estimated_effort': 'low',
            'dependencies': ['CMake', 'pybind11']
        })
        
        plan.append({
            'step': len(plan) + 1,
            'component': 'integration',
            'action': 'Integrate C++ components with Python service',
            'description': 'Create hybrid Python-C++ service architecture',
            'files_to_create': [
                'src/core/hybrid_engine.py',
                'src/core/cpp_interface.py'
            ],
            'estimated_effort': 'medium',
            'dependencies': ['Python C API']
        })
        
        return plan

def main():
    """Run optimization decision analysis"""
    
    # Load profiling report
    try:
        with open('profiling_report.json', 'r') as f:
            profiling_report = json.load(f)
    except FileNotFoundError:
        print("Profiling report not found. Run profiling first.")
        return
    
    # Load benchmark report
    try:
        with open('performance_report.json', 'r') as f:
            benchmark_report = json.load(f)
    except FileNotFoundError:
        print("Benchmark report not found. Run benchmark first.")
        return
    
    # Analyze optimization needs
    decision_engine = OptimizationDecisionEngine()
    decision = decision_engine.analyze_optimization_needs(
        profiling_report, benchmark_report
    )
    
    # Save decision
    with open('optimization_decision.json', 'w') as f:
        json.dump(decision, f, indent=2)
    
    # Print summary
    print("=== OPTIMIZATION DECISION REPORT ===")
    print(f"C++ Optimization Recommended: {decision['cpp_optimization_recommended']}")
    print(f"Priority: {decision['priority']}")
    
    if decision['cpp_optimization_recommended']:
        print("\nReasons:")
        for reason in decision['reasons']:
            print(f"  - {reason['issue']}: {reason['current_value']:.2f} (threshold: {reason['threshold']:.2f})")
        
        print(f"\nComponents to optimize: {', '.join(decision['components_to_optimize'])}")
        
        print("\nExpected improvements:")
        for component, improvement in decision['expected_improvements'].items():
            print(f"  - {component}: {improvement}")
        
        print(f"\nImplementation plan ({len(decision['implementation_plan'])} steps):")
        for step in decision['implementation_plan']:
            print(f"  Step {step['step']}: {step['action']} ({step['estimated_effort']} effort)")
    
    else:
        print("\nNo C++ optimization needed at this time.")
        print("Current performance meets requirements.")

if __name__ == "__main__":
    main()