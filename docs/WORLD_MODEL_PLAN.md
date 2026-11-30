# World Model Plan — Faithful 3D Worlds for Real Estate, Construction & Interiors

**Date:** 2026-11-30
**Goal:** Given an input (floor plan, photo, 360° pano, video, or text), produce a full, navigable, *metric* 3D world that matches the input exactly. Generation may fill in only what the input never showed, and it must be labelled as generated.

---

## 1. Where we are today (audit, 2026-11-30)

I inspected the generated sessions in `data/worlds/` and ran the pipeline live on the MI300X (`$DROPLET_IP`, container `interior-world`).

| Area | Finding | Impact |
|---|---|---|
| Floor-plan mode | `2D-Plans-Intro.jpg` is a **co-living floor** (~13 spaces: 6 single rooms, accessible room, 70.3 m² common area, 50.9 m² shared kitchen, stair, lift). The code (`plan_to_world.py:293`) recognises this filename and returns a **hard-coded 5-room Craftsman layout** (Entry/Kitchen/Dining/Living/Office) that comes from `US_CRAFTSMAN_10_GROUND-FLOOR-PLAN_650-1.jpg`. | Uploading the real plan gives the wrong building. Session `world_3a98d67a92` (prompt: "Shared Kitchen 50.9 m²…") output Craftsman rooms. |
| Eval numbers | The `2.26%` area error and `100%` adjacency compare **hand-typed room coordinates against hand-typed Craftsman labels**. Nothing is parsed from an image. | The headline benchmark doesn't measure the model. It needs a held-out test set. |
| Arbitrary plans | The "custom 3-room plan" gave `num_rooms` = 1 in one of its three runs (`world_8cd615b9b5`). | The OpenCV parser is fragile. |
| Image mode | Input living room → the output is a **different room** (TV wall, sectional and ceiling all changed). Live test: PSNR vs input is **18.0 dB** at `strength=0.62` and **21.3 dB** at `0.25`. "Exact" needs ≥ 30 dB. | SDXL repaints the observed view instead of preserving it. |
| Depth | `/estimate_depth` maps every scene to **1.3–7.5 m** (`7.5 - 6.2*norm`). Depth-Anything-V2-**Small** is relative, not metric. | All measurements are fake, which is unusable for real estate or construction. |
| Render server | It forces 768×512 (3:2) whatever the input aspect, so images get stretched. `guidance_scale=0` means `negative_prompt` is ignored. With no depth sent, ControlNet gets a grayscale photo. | Distorted and less controllable output. |
| Trained LoRA | `atlas-world-lora-mi300x` is saved in PEFT format (`base_model.model.*`), so diffusers matched **0 keys** and the LoRA was **never applied** (the log still said "Loaded"). | **Fixed on the droplet**: converted to `unet.*` keys and now loading. The source and the push script still need fixing. |
| Single-image "orbit" | The two novel views are pixel shifts plus `cv2.inpaint`, so parallax is tiny. | Not a real 3D world. |

**What is solid and worth keeping:** the layout-JSON-as-source-of-truth idea, the Shapely verifier, the parametric `RoomShell`/`Opening` proxy builder, the Viewfinder bundle/EXR I/O, the FastAPI + Three.js studio, and the MI300X deployment.

---

## 1b. Literature check: is the architecture right? (2026-11-30)

### How the leading systems are built
| System | Architecture | Output | Takeaway for us |
|---|---|---|---|
| **World Labs Atlas** (Sept 2026, [blog](https://www.worldlabs.ai/blog/atlas)) | One **multimodal autoregressive diffusion transformer** (rectified-flow latent diffusion, KV-cache), **pretrained from scratch**. Inputs are text, images, camera poses and depth; each image is grounded at a 3D pose ("spatial context"). The same model does reconstruction *and* generation: "the more it sees, the less it imagines". | Video up to 1440p, point clouds, **3D Gaussian splats** → meshes | Reconstruction and generation are one conditional model. Observed views stay faithful; unseen regions are generated. |
| **World Labs Marble** ([blog](https://www.worldlabs.ai/blog/marble-world-model)) | Undisclosed. Takes text, image(s), video or a **coarse 3D layout ("Chisel")**. | Splats (.spz/.ply), collider + high-quality meshes, video | **Layout-conditioned generation is exactly our idea.** It validates the "layout JSON as source of truth". |
| **NVIDIA Lyra** ([arXiv 2509.19296](https://arxiv.org/abs/2509.19296), ICLR 2026) and Lyra 2.0 ([arXiv 2604.13036](https://arxiv.org/pdf/2604.13036)) | **Post-trains** a camera-controlled video diffusion model (GEN3C) by **self-distilling** it into a feed-forward 3DGS decoder. Needs no multi-view capture data. | 3DGS | The cheapest route to a world model: post-train an open video model rather than pretrain. |
| **WorldGen** (Meta, [arXiv 2511.16825](https://arxiv.org/pdf/2511.16825)) | Text → layout/navigable structure first → generation → 3D | Traversable, interactive worlds | Layout first, then appearance: same as ours. |
| **Stepper** ([arXiv 2603.28980](https://arxiv.org/html/2603.28980)), **One2Scene** ([arXiv 2602.19766](https://arxiv.org/abs/2602.19766)) | Multi-view panorama diffusion + **feed-forward 3DGS reconstruction** | 3DGS | Pano/single-image modes should lift to splats, not use pixel-shift warps. |
| **Depth Anything 3** ([arXiv 2511.10647](https://arxiv.org/pdf/2511.10647v1)), **MapAnything** ([arXiv 2509.13414](https://arxiv.org/abs/2509.13414)), **AMB3R** ([arXiv 2511.20343](https://arxiv.org/pdf/2511.20343)) | Feed-forward any-view **metric** depth + camera pose. AMB3R adds a metric scale head on frozen VGGT in ~80 H100-hours. | Metric points + poses | Replaces ORB/RANSAC and the fake 1.3–7.5 m depth. The fine-tuning cost fits one MI300X. |
| **Floor plan → 3D/BIM**: [arXiv 2306.01642](https://arxiv.org/pdf/2306.01642) (CubiCasa5k → IFC), [Raster2Seq 2602.09016](https://arxiv.org/pdf/2602.09016), multi-unit plans [2408.01526](https://arxiv.org/pdf/2408.01526), [Sketch2BIM 2510.20838](https://arxiv.org/pdf/2510.20838) | Segmentation/detection or polygon-sequence vectorisation → walls/openings → IFC | BIM / IFC | Confirms the plan branch: vectorise (not hard-code), then extrude. |

### Verdict on our architecture
| Layer | Ours today | Field (2025–26) | Verdict |
|---|---|---|---|
| Control / structure | Metric layout JSON + Shapely verifier + parametric proxy | Marble Chisel, WorldGen layouts | ✅ **Right, and it's our differentiator.** Atlas takes no floor plans and gives no metric guarantees. Real estate and construction need ours. |
| Plan understanding | Hard-coded rooms + fragile OpenCV | Learned vectorisers + OCR → IFC | ❌ Replace |
| Reconstruction of observed input | None (ORB poses, fake-scaled small-depth model) | Feed-forward metric recon (DA3, MapAnything, VGGT-family) | ❌ Missing. This is why nothing matches the input. |
| Appearance / generation | Per-view **SDXL-Turbo img2img** + ControlNet, projected onto the proxy | Camera-conditioned **multi-view / video diffusion** with 3D spatial context | ❌ 2023-era. Each view is generated independently, so it can't be consistent or exact. |
| 3D representation | Textured proxy mesh + per-view depth EXR | **3D Gaussian splats** (+ mesh conversion, collider) | ⚠ Keep the mesh for BIM/measurement; add 3DGS for appearance. |
| "Training" | 10-epoch style LoRA on SDXL-Turbo (was not even loading) | Pretrain from scratch (Atlas) **or** post-train an open video model (Lyra) | ❌ Style LoRA ≠ world model. Use the Lyra-style post-training route. |

**In short:** the *control layer* (layout → proxy → verifier) is correct and worth keeping. The *appearance/generation layer* and the *missing reconstruction layer* are the wrong architecture for "exactly the same as the input".

### Recommended target architecture (post-train, don't pretrain)
```
                 ┌──────────── INPUT ─────────────┐
  floor plan     photos / video / pano            text
      │                 │                           │
  Plan vectoriser   Metric recon (DA3 / MapAnything   Qwen layout LoRA
  + OCR scale       / VGGT+scale head) → poses,          │
      │             metric points, room planes           │
      └──────────►  METRIC SCENE GRAPH (layout JSON)  ◄──┘   ← verifier (Shapely), IFC export
                              │  render proxy depth/semantics from any camera
                              ▼
     Camera-conditioned video/multi-view diffusion (open model, e.g. GEN3C-class),
     POST-TRAINED with LoRA on indoor walkthroughs; conditioned on
     (a) observed images at their poses (locked), (b) proxy depth/semantic renders
                              │
                              ▼
     3DGS: per-scene optimisation on observed + generated views,
     or a Lyra-style self-distilled feed-forward 3DGS decoder
                              │
                              ▼
     Studio (Three.js + splat renderer) · GLB/mesh · IFC · area schedule · provenance mask
```

**Post-training data (indoor):** ScanNet++, Hypersim, Structured3D, 3D-FRONT renders (from *our own* proxy builder), and real-estate walkthrough videos. **Compute:** LoRA post-training a several-billion-parameter video model fits in 192 GB, but ROCm support for each repo must be checked first. **Licences:** check each base model's licence for commercial use before building on it.

---

## 2. Core design principle

> **Reconstruct what was observed. Generate only what was not. Verify against the input.**

Every world becomes three linked layers:

1. **Metric scene graph (source of truth):** walls, openings, rooms, floors, furniture, in metres, with provenance (`observed` / `inferred` / `generated`).
2. **Appearance layer:** 3D Gaussian Splats (and/or a baked-texture mesh), which reproduce the input pixels exactly wherever they were observed.
3. **Deliverables:** GLB/USD for viewing, **IFC** for construction/BIM, and a measurements/area schedule for real estate.

Generation (diffusion) is a *fill-in* tool with confidence masks, never the renderer of observed content.

---

## 3. Pipeline per input type

### A. 2D floor plan → building (real estate, construction)
1. **Plan vectorisation model:** walls, doors, windows, room polygons, stairs and lifts. Train on CubiCasa5k (plus other public plan datasets) on the MI300X. Delete the filename-based hard-coded layout.
2. **OCR** (e.g. PaddleOCR) for room names, area labels (`15.3 m²`, `123.52 ft²`) and dimension strings.
3. **Scale solver:** least-squares fit of the px→m scale from every area label and dimension line, with a reported residual.
4. **Graph build:** rooms and adjacency from shared doors → `RoomShell`/`Opening` → existing verifier.
5. **Furnishing (optional):** the Qwen layout LoRA proposes furniture per room type, and the verifier accepts or rejects it.
6. **Export:** GLB + IFC (`ifcopenshell`) + area schedule. Multi-floor stacking comes later.

### B. Photos / video → as-built world (interiors, inspection, listings)
1. **Poses + dense geometry:** feed-forward multi-view reconstruction (VGGT, already scaffolded in `pipelines/stage1_reconstruct/`, or MASt3R) instead of ORB + essential matrix.
2. **3D Gaussian Splatting** optimised on the frames, giving exact photoreal replay. Check ROCm support for `gsplat`; there is a pure-PyTorch fallback.
3. **Metric scale:** metric depth (MoGe-2 / Depth Pro / DA-V2-Metric-Indoor-Large), plus an optional single user-provided measurement.
4. **Layout extraction:** planes → walls/floor/ceiling → scene graph, so measurements and IFC work for scans too.
5. **Hole filling only:** regions never seen are filled by inpainting/multi-view diffusion and marked `generated`.

### C. Single photo → world
1. **Lock the input view:** the original pixels are the texture for that camera, never repainted.
2. Metric depth + layout estimate → room box.
3. Camera-conditioned **multi-view diffusion** (Stable Virtual Camera–class model) conditioned on the input image generates the side and back views. Then fuse into 3DGS.
4. Show a "generated %" overlay. A single photo can't give an "exact" back wall, so the product must say so.

### D. 360° panorama → room
Pano metric depth + layout (HorizonNet-style) → room box + splats. A pano covers almost every view, so faithfulness should be high.

### E. Text → new design (interiors, concept)
This is the one mode where invention is the goal. Use Qwen layout LoRA → verifier → proxy → **multi-view-consistent texturing**: texture once in UV/world space instead of running per-view SDXL, so views agree.

### F. Restyle an existing world
Geometry is locked. SAM-2 masks pick objects/surfaces, and the selected regions are restyled with depth + edge control. Everything else stays pixel-identical.

---

## 4. How we measure "exact same"

Replace `eval_harness.py` with a held-out benchmark. The current figures in the second column come from today's live test and audit.

| Metric | Target | Current |
|---|---|---|
| Input-view re-render PSNR / LPIPS | ≥ 30 dB / ≤ 0.10 | 18–21 dB |
| Held-out frame PSNR (video, every 8th frame left out) | ≥ 26 dB | not measured |
| Metric scale error vs tape/plan labels | ≤ 3 % | unknown (depth is fake) |
| Plan room IoU / door+window recall | ≥ 0.90 / ≥ 0.90 | not measured on real plans |
| Room area error vs plan labels (held-out plans) | ≤ 3 % | not measured |
| Generated-pixel share (reported, not hidden) | shown per world | not shown |

Test set: ~50 CubiCasa test plans + both reference plans in `assets/reference/` hand-labelled + 10 phone videos of real rooms with tape measurements.

---

## 5. Roadmap

**Phase 0 — Make it honest & stable (≈1 week)**
- [x] Deploy render server in an isolated container on the droplet (`/root/interior-world`, localhost-only port).
- [x] Fix LoRA loading (PEFT → diffusers keys) on the droplet.
- [ ] Fix `train_atlas_world_mi300x.py` / `push_world_to_hf.py` to save diffusers-format LoRA; re-upload.
- [ ] Remove the filename → hard-coded-layout shortcut; fix eval GT so it uses the correct image.
- [ ] Render server: keep aspect ratio (dims rounded to multiples of 64), never repaint the observed view, always send real depth.
- [ ] `edit_layout` zip race (lock + atomic `os.replace`).
- [ ] `git init` + GitHub remote.

**Phase 1 — Floor plans that are right (≈2–3 weeks)**
Plan vectoriser + OCR + scale solver → correct co-living plan → IFC export → plan benchmark.

**Phase 2 — Exact capture from video/photos (≈3–4 weeks)**
VGGT poses → 3DGS → metric scale → layout extraction → splat viewer in Studio → held-out-frame benchmark.

**Phase 3 — Single image & pano worlds (≈3 weeks)**
Metric depth + locked input view + multi-view diffusion fill → 3DGS, with a generated-region overlay.

**Phase 4 — Design & restyle (≈2–3 weeks)**
Consistent world-space texturing for text mode; SAM-2 masked restyle; Qwen layout LoRA wired into text and plan furnishing.

**Phase 5 — Product verticals**
Real estate: listing tour, area schedule, floor-plan + 3D sync. Construction: IFC round-trip, as-built vs design diff (scan vs plan). Interiors: catalogue furniture swap, BOQ/cost export.

---

## 6. GPU usage (MI300X, 192 GB)

- **Inference server:** ControlNet + SDXL-Turbo + LoRA uses ~7% VRAM, and a warm render takes **0.26 s/frame**. There's plenty of room to add metric depth, VGGT, the multi-view diffusion model and 3DGS training in the same container.
- **Training jobs:** plan vectoriser (CubiCasa), diffusers-format LoRA retrain, Qwen layout LoRA refresh.
- **Shared droplet:** the `slm` / Ollama project uses the same GPU. Ours stays in container `interior-world`, folder `/root/interior-world`, port `127.0.0.1:30001` (reach it via SSH tunnel). Don't touch `/shared-docker` or the `rocm` container.
