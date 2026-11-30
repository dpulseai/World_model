# Stage 2 Layout Planner Benchmark Report

**Hardware Target**: AMD Instinct MI300X (192GB VRAM, ROCm 6.x)  
**Dataset**: Metaverse-AI-Lab/M3DLayout (Infinigen BSD-3-Clause Commercial Holdout Set)  
**Total Test Rooms**: 25

## Summary Performance

| Metric | Base Qwen2.5-7B-Instruct | Fine-Tuned MI300X LoRA | Delta |
| :--- | :---: | :---: | :---: |
| **JSON Parse Validity** | 92.0% | 100.0% | +8.0% |
| **0-Shot Verifier Pass Rate** | 0.0% | 8.0% | **+8.0%** |
| **Final Pass Rate (<=3 retries)** | 0.0% | 20.0% | **+20.0%** |
| **Avg Latency per Room** | 21.26s | 37.65s | - |

## Verifier Violations (Attempt 1)

| Geometric Rule | Base Model Violations | Fine-Tuned Violations | Reduction |
| :--- | :---: | :---: | :---: |
| `pairwise_collision` | 94 | 21 | 77.66% |
| `room_bounds` | 67 | 19 | - |
| `wall_anchor` | 46 | 7 | - |
| `walkway_clearance` | 22 | 3 | - |
| `door_swing` | 0 | 0 | - |
