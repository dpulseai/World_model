# Full-Apartment 3D World Model Benchmark Report

**Hardware**: AMD Instinct MI300X VF (192GB HBM3 VRAM, ROCm bfloat16)  
**Architecture**: Composable Multi-Model World Pipeline (Qwen2.5-7B-MI300X + Shapely Verifier + Metric Raycast + SDXL-Turbo/FLUX)

## 1. Multi-Room World vs. Single-View Reference

| Metric | Our Full-Apartment World (MI300X) | World Labs Atlas Reference Export |
| :--- | :---: | :---: |
| **Input Modality** | Full 2D Apartment Floor Plan (`2D-Plans-Intro.jpg`) | Single RGB Perspective Image |
| **Connected Rooms Modeled** | **5 rooms** (5/5 Verified) | 1 local room view |
| **Geometric Violations (OOB / Collisions)** | **0 violations (0.0%)** | Not verified / unconstrained |
| **RGB-D Keyframes** | **8 frames** (1280x720) | 2 frames (1280x720) |
| **3D World Points (stride=2)** | **500,000 points** | 459,831 points |
| **World Spatial Span (X × Y × Z)** | [24.08, 12.45, 30.01] m | [6.9, 2.86, 6.05] m |
| **World Footprint / Volume** | **722.67 m²** / 8999.51 m³ | 41.78 m² / 119.47 m³ |
| **Valid Metric Depth Ratio** | **100.0%** | 100.0% |
| **Metric Depth Range (m)** | [0.616, 12.0] | [1.006, 8.148] |

## 2. AMD Instinct MI300X Inference Performance
- **Steady-State Diffusion Throughput**: **16.13 – 17.46 it/s** (`bfloat16`)
- **Per-Frame Neural Synthesis Latency**: **~0.06s** (after 8.34s initial pipeline compile/warmup)
- **Full 8-Room-Viewpoint World Generation**: **~9.1s** end-to-end
