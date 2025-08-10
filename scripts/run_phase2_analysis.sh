#!/bin/bash
# run_phase2_analysis.sh

echo "Starting Phase 2: Performance Analysis"

# Ensure service is running
echo "Checking service health..."
curl -f http://localhost:8080/health || {
    echo "Service not running. Please start the service first."
    exit 1
}

# Run automated analysis
echo "Running automated analysis pipeline..."
python scripts/automated_analysis.py --duration 5 --output-dir phase2_results

# Generate summary report
echo "Generating summary..."
python -c "
import json
with open('phase2_results/final_analysis_report.json', 'r') as f:
    report = json.load(f)

print('=== PHASE 2 ANALYSIS COMPLETE ===')
decision = report['analysis_summary']['optimization_decision']
print(f'C++ Optimization Needed: {decision[\"cpp_optimization_recommended\"]}')
print(f'Priority: {decision[\"priority\"]}')

if decision['cpp_optimization_recommended']:
    print('\\nRecommended optimizations:')
    for component in decision['components_to_optimize']:
        print(f'  - {component}')
    
    print('\\nExpected improvements:')
    for comp, improvement in decision['expected_improvements'].items():
        print(f'  - {comp}: {improvement}')
    
    print('\\nReady for Phase 3: C++ Implementation')
else:
    print('\\nCurrent Python implementation is sufficient.')
    print('No C++ optimization needed at this time.')
"

echo "Phase 2 analysis complete. Results in phase2_results/"