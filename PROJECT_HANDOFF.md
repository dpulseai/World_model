# Interior-Model (Atlas 3D World Studio) — Project Handoff & Context

**Last Updated:** 2026-11-30  
**Workspace Root:** `C:\Users\HP\projects\Interior-model`  
**Python Environment:** `C:\Users\HP\miniconda3\envs\thermo_agent\python.exe`

---

## 1. Context & System Architecture

This project builds a **World Labs Atlas / Viewfinder-style interactive 3D Interior World Platform** where **verified metric architectural layout JSON** acts as the geometric source of truth, driving closed proxy geometry, ControlNet-Depth + SDXL-Turbo LoRA neural rendering, projective UV texture baking, and interactive layout editing.

### Core Pipeline Flow
1. **Input Ingestion (5 Modes):**
   - `plan_2d_prompt` (2D Floor Plan + Prompt): Parses `2D-Plans-Intro.jpg` (calibrated 5-room ground floor) or any arbitrary uploaded 2D plan image via OpenCV wall/doorway segmentation (`_parse_arbitrary_2d_plan`) into `ApartmentRoomZone` objects verified by Shapely (`verify_scene`).
   - `text_only`: Generates multi-room verified apartment layout + stylized world.
   - `image_prompt`: Estimates bilateral-filtered Depth-Anything-V2 depth, creates 3 Z-buffer + `cv2.inpaint` parallax viewpoints (`Left Orbit`, `Primary View`, `Right Orbit`), and wraps the scene in a closed `14.0 m` ambient surround sphere (`build_single_image_proxy_mesh`).
   - `panorama_prompt`: Projects a 2:1 equirectangular panorama into 6 overlapping `76°` FOV rectilinear cameras with wrap-blended depth (`_generate_from_panorama_with_eq`) and builds a watertight `120x60` depth-displaced 3D sphere (`build_panorama_proxy_mesh`).
   - `video_prompt`: Samples up to 8 diverse keyframes, estimates relative camera poses via ORB + RANSAC `cv2.findEssentialMat` / `cv2.recoverPose`, aligns depth scales across frames (`_estimate_video_poses`), and renders watertight nearest-frame depth meshes.
2. **Proxy Geometry & Projective UV Baking (`pipelines/world_model/proxy_builder.py`):**
   - Extrudes floors, ceilings, interior/exterior walls with exact door/window cutouts, furniture primitives, and a `1.8 m` exterior courtyard/sky backdrop (`_build_scene_primitives_detailed`) so windows never hit black voids.
   - Projectively bakes MI300X photorealistic renders onto clean planar faces (`1024x1024` JPEG atlas) for cross-view consistency.
   - Exports textured `world_proxy.glb` (`trimesh`), structured `layout.json`, Viewfinder `.zip` (`scene.json`, `cameras.json`, `export.json`, RGB PNGs, `.exr` float32 depth maps, confidence PNGs, `world.ply`), and pinhole-free raycast `flythrough.gif`.
3. **Interactive Studio (`frontend/public/atlas.html`):**
   - Three.js viewport defaulting to clean architectural presentation (`showCams = false`, `showGrid = false`, automatic roof cutaway above `Y = 2.68 m`), Orbit & WASD Walk navigation, Solid 3D / Splats / Cameras / Grid toggles, live furniture editing (`Move Sofa`, `Rotate Table`), custom camera keyframe path GIF export, `.glb` and `.zip` downloads.

---

## 2. What Has Been Done So Far (Verified)

- **Pure-Python Viewfinder EXR I/O & Bundle Schema (`exr_io.py`, `world_schema.py`):** ZIP-compressed `HALF` and `FLOAT` `.exr` depth roundtrip + idempotent `frame_id` prefix handling on Viewfinder `.zip` export.
- **Parametric Proxy & Backdrop (`plan_to_world.py`, `proxy_builder.py`):** Replaced hardcoded walls with fully parametric `RoomShell` + `Opening` slicing, added exterior greenery/sky backdrop, fixed CCW winding on horizontal `+Y`/`-Y` faces, implemented `build_single_image_proxy_mesh` and `build_panorama_proxy_mesh`, and added textured `.glb` + `layout.json` export.
- **Atlas Engine & API (`atlas_engine.py`, `backend/app/routers/worlds.py`):**
  - Implemented all 5 generation modes, deterministic `seed=42` MI300X conditioning, selective-room re-render on `edit_layout`, and crisp proxy-raycast `export_flythrough_gif`.
  - Exposed endpoints: `/api/worlds`, `/api/worlds/generate`, `/api/worlds/{id}/customize`, `/api/worlds/{id}/render_photoreal`, `/api/worlds/{id}/edit` (returns HTTP `422` when `verify_scene` rejects a collision/out-of-bounds edit), `/api/worlds/{id}/export`, `/api/worlds/{id}/export_glb`, `/api/worlds/{id}/layout.json`, `/api/worlds/{id}/flythrough.gif`, `/api/worlds/{id}/render_path_gif`.
  - Configured `POST /api/worlds/generate` to auto-run MI300X photoreal rendering on `plan_2d_prompt` / `text_only` while keeping uploaded real photos, panoramas, and videos unaltered unless the user clicks **Render Photoreal (MI300X)** or **Style**.
- **Non-Circular Evaluation Benchmark (`pipelines/world_model/eval_harness.py`, `data/world_eval_report.md`):**
  - Verifier pre-filter vs. post-repair (`N=200`, $\sigma=0.45\text{ m}$): `3.5%` raw pre-filter pass rate (`96.5%` rejected) → `82.5%` post-repair pass rate (avg `1.85` retries). Held-out ergonomic checks outside the 7 Shapely rules passed (`72.0%–94.8%` free floor ratio, sofa-coffee-table `1.05 m`, desk-chair `0.9 m`).
  - Floor plan fidelity vs. `2D-Plans-Intro.jpg` (plan-derived scale): **`2.26%`** mean room area error (`Entry 6.66%`, `Kitchen 1.51%`, `Dining 0.93%`, `Living 0.32%`, `Office 1.85%`), **`100.0%`** adjacency recall (`4/4`).
  - Render void & consistency (`apartment_demo_default`): **`0.00%`** mean camera void pixel rate, **`0.00%`** intermediate flythrough void rate, adjacent-camera HSV cosine consistency improved from `0.6854` (raw) to **`0.8217`** (proxy UV-baked).
- **4-Mode End-to-End Verification (`Playwright` + FastAPI):** Verified custom 3-room blueprint (`3` rooms, `369,852 B` `.glb`), single photo (`3` frames, `modeType=single_image`, `1,626,664 B` `.glb`, `10`-frame GIF), 360° panorama (`6` views, `modeType=panorama`, `1,577,456 B` `.glb`), and walkthrough video (`8` frames, `x_span=1.091 m`, `z_span=3.462 m`) with `0` browser page errors.

---

## 3. Cloud GPU Details (AMD Instinct MI300X)

- **Provider / Instance:** DigitalOcean GPU Droplet (`AMD Instinct MI300X VF`, 192 GB HBM3 VRAM)
- **Droplet IP:** stored locally in `.env.local` as `DROPLET_IP=...` (git-ignored; this repo is public). In PowerShell: `$DROPLET_IP = "<ip>"`
- **SSH Key (Windows):** `$HOME\.ssh\id_ed25519`
- **Shared droplet:** another project (SLM / Ollama) uses the `rocm` and `slm` containers and `/shared-docker`. **Do not touch those.**
- **Our container (set up 2026-11-30):** `interior-world` (image `rocm/pytorch:rocm10.2.0_ubuntu26.04_py3.14_pytorch_release_2.15.0`)
  - Host folder `/root/interior-world` → `/workspace` (`server/`, `models/`, `models_hf/`, `hf_cache/`, `outputs/`, `logs/`)
  - Port **`127.0.0.1:30001` on the droplet** (localhost only, not public). Reach it via SSH tunnel.
  - Installed: diffusers 0.43, transformers 5.24, peft 0.22, fastapi, uvicorn, opencv-headless
  - LoRA: the HF adapter is PEFT format (`base_model.model.*`), which diffusers silently ignored. It's converted to `/workspace/models/atlas-world-lora-diffusers/pytorch_lora_weights.safetensors` (`unet.*` keys) and now really loads.
  - Live test: warm render 0.26 s/frame, ~7% VRAM. See `docs/WORLD_MODEL_PLAN.md` for the faithfulness results.
- **Models Loaded on GPU:**
  - `diffusers/controlnet-depth-sdxl-1.0` + `stabilityai/sdxl-turbo` (`bfloat16`)
  - Trained LoRA: `models/atlas-world-lora-mi300x` (10-epoch SDXL-Turbo LoRA trained on MI300X; stored on Hugging Face)
  - `depth-anything/Depth-Anything-V2-Small-hf` (for `/estimate_depth` on single image, panorama, and video modes)
- **GPU Endpoints:**
  - `GET /health` → GPU readiness & model list
  - `POST /estimate_depth` → Depth-Anything-V2 metric depth PNG (`uint16`)
  - `POST /render` → ControlNet-Depth + SDXL-Turbo + LoRA photoreal synthesis (supports deterministic `seed` and `negative_prompt`)
- **Fallback Behavior:** If the droplet is powered off or unreachable on `127.0.0.1:30000`, `atlas_engine.py` gracefully falls back to local CPU PBR shading (`local_pbr_enhance`) and bilateral planar depth estimation without crashing.
- **Billing Note:** Power off / destroy `$DROPLET_IP` on DigitalOcean when not actively rendering; all weights and scripts are backed up on Hugging Face so a fresh droplet can be restored anytime.

---

## 4. Repositories (GitHub & Hugging Face)

- **GitHub:** Not set up. The folder is **not a git repository yet** (no `.git`), so there is no local history either. Run `git init` first (a `.gitignore` is already in place).
- **Hugging Face Model & Code Repo:** `https://huggingface.co/vedantjadhav701/interior-layout-qwen2.5-7b-mi300x`
  - Contains trained LoRAs (`layout-qwen-mi300x/`, `atlas-world-lora-mi300x/`), latest `world_model/` files (`plan_to_world.py`, `proxy_builder.py`, `atlas_engine.py`, `viewfinder_studio.py`, `world_schema.py`, `eval_harness.py`, `worlds.py`, `atlas.html`, `mi300x_render_server.py`), and `benchmarks/world_eval_report.md` + `world_eval_results.json`.

---

## 5. Commands for Activating the Simulation / App

Run these in separate PowerShell terminals from `C:\Users\HP\projects\Interior-model`:

### Step A — Check / Start MI300X Render Server & Open SSH Tunnel (Terminal 1)
```powershell
# 1. Start render server in OUR container (only needed after droplet/container restart)
ssh -i "$HOME\.ssh\id_ed25519" root@$DROPLET_IP "docker start interior-world; docker exec -d interior-world bash -c 'cd /workspace && python3 server/mi300x_render_server.py > logs/render_server.log 2>&1'"

# 2. Keep SSH tunnel open: local 127.0.0.1:30000 -> droplet 127.0.0.1:30001 -> container :30000
ssh -N -L 30000:127.0.0.1:30001 -i "$HOME\.ssh\id_ed25519" root@$DROPLET_IP
```

### Step B — Start FastAPI Backend on `:8000` (Terminal 2)
```powershell
cd C:\Users\HP\projects\Interior-model
C:\Users\HP\miniconda3\envs\thermo_agent\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### Step C — Start Vite Frontend Dev Server on `:5173` (Terminal 3)
```powershell
cd C:\Users\HP\projects\Interior-model\frontend
npm run dev
```
- **Studio URL:** `http://localhost:5173/atlas.html`

### Step D — Health Checks & Benchmarks
```powershell
# Verify FastAPI & MI300X tunnel
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:30000/health

# Run non-circular evaluation harness (writes data/world_eval_report.md & data/world_eval_results.json)
C:\Users\HP\miniconda3\envs\thermo_agent\python.exe -m pipelines.world_model.eval_harness
```

---

## 6. Workspace Folder Structure

```text
Interior-model/
├── PROJECT_HANDOFF.md                     # This file (start here)
├── pyproject.toml
├── .gitignore                             # Ready for `git init` (excludes data/worlds, exports, node_modules, …)
├── assets/
│   └── reference/                         # INPUT reference files used by the code
│       ├── 2D-Plans-Intro.jpg             # Calibrated 5-room plan (default for plan_2d_prompt + eval)
│       ├── viewfinder-2026-11-27-05-24-08.zip   # World Labs reference bundle (viewfinder_studio.py)
│       ├── US_CRAFTSMAN_10_GROUND-FLOOR-PLAN_650-1.jpg
│       ├── low-budget-middle-class-3-bhk-flat-interior-design-1024x640.png
│       └── chisel/                        # Chisel courtyard comparison outputs (zip + gif, ~70 MB)
├── docs/
│   ├── interior_model.md                  # Full system spec
│   ├── interior_model_specification_and_benchmarks.pdf
│   └── sessions/                          # session.md, session2.md (agent conversation IDs)
├── scripts/                               # One-off tools — run from repo root: python -m scripts.<name>
│   ├── generate_pdf_documentation.py      # -> docs/interior_model_specification_and_benchmarks.pdf
│   ├── generate_verified_2bhk.py          # -> data/sample_2bhk_result.json
│   └── pack_bundle.py                     # -> runs amd_mi300x_bundle/pack_bundle.py
├── exports/                               # Downloaded studio outputs (flythrough GIFs, viewfinder zips, bundle zip)
├── archive/
│   └── atlas_old_root_copy.html           # Stale older copy of atlas.html (live one is frontend/public/atlas.html)
├── artifacts/                             # Old stage1–4 pipeline project outputs (proj_*/ .glb)
├── amd_mi300x_bundle/                     # Cloud GPU training, benchmark & render server scripts
│   ├── models/layout-qwen-mi300x/
│   ├── stage2_layout/
│   └── world_model/
│       ├── mi300x_render_server.py        # FastAPI GPU server (ControlNet-Depth + SDXL-Turbo + Depth-Anything-V2)
│       ├── train_atlas_world_mi300x.py    # 10-epoch SDXL-Turbo LoRA trainer
│       ├── benchmark_world_mi300x.py
│       ├── push_world_to_hf.py
│       └── run_world_mi300x.py
├── backend/
│   └── app/
│       ├── config.py
│       ├── main.py                        # FastAPI app mounting projects, jobs, styles, worlds routers
│       └── routers/worlds.py              # World Studio REST endpoints (/generate, /edit, /export_glb, etc.)
├── data/                                  # Runtime data (paths hard-coded in code — keep layout as is)
│   ├── interior_studio.db                 # SQLite DB (moved from root; config.py updated)
│   ├── renders/                           # Reference interior renders
│   ├── worlds/
│   │   ├── _uploads/                      # Uploaded plans, images, panos, videos
│   │   └── apartment_demo_default/        # Default world session (world.zip, world_proxy.glb, layout.json, flythrough.gif)
│   ├── world_eval_report.md               # Non-circular benchmark report
│   └── world_eval_results.json
├── frontend/
│   ├── package.json
│   ├── public/
│   │   ├── atlas.html                     # Primary World Labs Atlas-style 3D Studio UI
│   │   ├── world_studio.html
│   │   └── apartment_viewer.html
│   └── src/                               # React/Vite TypeScript app components & store
├── pipelines/
│   ├── stage1_reconstruct/                # VGGT reconstruction, plane fitting, metric scaling
│   ├── stage2_layout/                     # Qwen layout agent, QLoRA trainer, Shapely geometry_verifier.py
│   ├── stage3_assets/                     # Asset retrieval & scene assembly
│   ├── stage4_render/                     # Flux renderer, condition preprocessor, LoRA registry
│   └── world_model/                       # Core Atlas 3D World Engine
│       ├── atlas_engine.py                # 5-mode world generator, selective-room edit loop, MI300X client
│       ├── eval_harness.py                # Non-circular verifier + plan fidelity + render void/consistency harness
│       ├── exr_io.py                      # Pure-Python Viewfinder EXR reader/writer
│       ├── plan_to_world.py               # Parametric room-shell builder & OpenCV arbitrary 2D plan parser
│       ├── proxy_builder.py               # Projective UV texture baker, watertight image/pano meshes, GLB exporter
│       ├── viewfinder_studio.py           # Studio JSON payload serializer
│       └── world_schema.py                # WorldBundle, WorldFrame, CameraIntrinsics/Extrinsics, ZIP export/import
└── shared/
    └── schemas/                           # Shared Pydantic RoomShell, Opening, FurnitureItem, SceneGraph schemas
```

---

## 7. Status Check (2026-11-30)

- **Code vs. this doc:** All modules, endpoints and files listed in sections 1–2 exist. The backend imports cleanly (25 routes) and the eval report numbers in `data/world_eval_report.md` match section 2.
- **Not re-verified today:** The pytest suite and the Playwright 4-mode run were not re-run.
- **GPU:** The new droplet needs the render server redeployed (see the warning in section 3). Until then the app runs on the local CPU fallback.
- **Todo #1 (zip race) is still open:** `edit_layout` has no lock and no atomic `os.replace` write yet.
- **Folder reorganised:** Root clutter moved into `assets/`, `docs/`, `scripts/`, `exports/` and `archive/`. Path references updated in `backend/app/routers/worlds.py`, `backend/app/config.py`, `pipelines/world_model/{atlas_engine,plan_to_world,viewfinder_studio}.py` and `scripts/*`.
- **Not updated:** Scripts in `amd_mi300x_bundle/` that run on the droplet still use bare `2D-Plans-Intro.jpg` / `viewfinder-…zip` relative to their own cwd. Pass `--plan` explicitly when running them locally.

---

## 8. Next Steps (Todo)

0. ~~Redeploy MI300X render server~~ **Done 2026-11-30** (container `interior-world`). **Full roadmap: [docs/WORLD_MODEL_PLAN.md](docs/WORLD_MODEL_PLAN.md)**. Do Phase 0 there first: the floor-plan mode currently ignores the uploaded plan.

1. **Fix Concurrent `world.zip` Write Race in `edit_layout`:**
   - Observed in FastAPI logs (`POST /api/worlds/{id}/edit` → `500 BadZipFile` when rapid/double edits write `world.zip` concurrently). Fix by adding a per-session `threading.Lock` and writing atomically via a `.zip.tmp` file + `os.replace()`.
2. **Integrate `layout-qwen-mi300x` into `text_only` & Arbitrary Plan Furniture Generation:**
   - Wire the trained Qwen-2.5-7B layout LoRA to generate novel multi-room floor plans and style-matched furniture layouts dynamically from open-ended text prompts.
3. **Upgrade `video_prompt` & `image_prompt` Reconstruction:**
   - Move `video_prompt` from nearest-frame watertight depth switching to multi-view projective UV baking / merged room proxy geometry, and add optional MI300X outpainting on single-image side wings for wider 3D orbits.
4. **Richer Architectural Details in Proxy Geometry:**
   - Add multi-part low-poly furniture proxies (sofa back/armrests/cushions, table legs, chair silhouettes, window frames/mullions) instead of single AABBs so both `Solid 3D` and exported `.glb` models look sculptural.
5. **Re-run `eval_harness.py` & Set Up GitHub Remote:**
   - Re-run `python -m pipelines.world_model.eval_harness` after final edits, add unit tests for the 4 arbitrary input modes, and configure a GitHub remote if versioned remote git backup is needed alongside Hugging Face.
