# World Model Evaluation Report (Non-Circular & Proxy-First)

## 1. Layout Verifier Pre-Filter vs. Post-Repair (Addressing Circularity)
- **Raw Unverified Candidate Pass Rate** (N=200, $\sigma=0.45\text{m}$ perturbations): **3.5%**
- **Verifier Rejection Rate before filtering**: **96.5%**
- **Post-Repair Pass Rate**: **82.5%** (avg **1.85** retries on failed samples)
- **Pre-Filter Violation Breakdown**: `{"room_bounds": 173, "wall_anchor": 185, "pairwise_collision": 65, "window_overlap": 32}`
- **Independent Held-Out Plausibility Checks** (outside the 7 Shapely verifier rules):
  - Living Room Sofa <-> Coffee Table distance: **1.05 m** (`pass=True`)
  - Office Desk <-> Chair distance: **0.9 m** (`pass=True`)
  - Room Navigable Free-Floor Ratio: `Entry Hall=94.8%, Kitchen=87.6%, Dining Room=88.4%, Living Room=72.0%, Office=79.3%`

## 2. Floor Plan Fidelity (`2D-Plans-Intro.jpg`)
- **Scale Disclosure**: Derived from 2D floor plan proportions & stated square-footage annotations (not monocular depth calibration).
- **Mean Room Area Error**: **2.26%**
- **Room Topology Adjacency Recall**: **100.0%** (4/4 doorway & open-archway room edges preserved)

| Room | Plan GT (m²) | Modeled (m²) | Error % |
|---|---:|---:|---:|
| Entry Hall | 11.48 | 12.24 | 6.66% |
| Kitchen | 23.39 | 23.04 | 1.51% |
| Dining Room | 22.96 | 22.75 | 0.93% |
| Living Room | 17.44 | 17.50 | 0.32% |
| Office | 10.06 | 10.25 | 1.85% |

## 3. Render Void Rate & Cross-View Consistency
- **Mean Camera Void Pixel Rate (Proxy + Exterior Courtyard Backdrop)**: **0.00%**
- **Intermediate Flythrough Camera Void Rate**: **0.00%**
- **Adjacent-Camera HSV Consistency (Raw vs Proxy-Baked)**: `0.6854` -> **`0.8217`**
