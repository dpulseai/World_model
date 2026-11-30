"""
pipelines.world_model.viewfinder_studio
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Builds a World Labs Viewfinder-style interactive 3D World Studio (`world_studio.html`)
that renders:
  1. Full-Apartment 3D Point Cloud / Splat World generated from a 2D floor plan
     (`data/apartment_world_viewfinder.zip`).
  2. World Labs Atlas Reference World (`viewfinder-2026-11-27-05-24-08.zip`)
     imported directly from its RGB + EXR Depth + Confidence + cameras.json.

All point clouds (downsampled cleanly to ~140k vertices per world for smooth
60fps WebGL), camera frustums, and keyframe thumbnails are self-contained.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pipelines.world_model.proxy_builder import (
    build_proxy_payload,
    build_single_image_proxy_mesh,
)
from pipelines.world_model.world_schema import WorldBundle


def _encode_thumb_b64(rgb: np.ndarray, thumb_w: int = 256, thumb_h: int = 144) -> str:
    img = Image.fromarray(rgb).resize((thumb_w, thumb_h), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_depth_preview_b64(depth: np.ndarray, thumb_w: int = 256, thumb_h: int = 144) -> str:
    d = np.nan_to_num(depth, nan=10.0, posinf=10.0, neginf=0.5)
    d_norm = np.clip((d - 0.5) / 8.0, 0.0, 1.0)
    # Turbo-like false color ramp
    r = np.clip(255 * (1.0 - d_norm), 0, 255).astype(np.uint8)
    g = np.clip(255 * (1.0 - np.abs(d_norm - 0.5) * 2.0), 0, 255).astype(np.uint8)
    b = np.clip(255 * d_norm, 0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    return _encode_thumb_b64(rgb, thumb_w, thumb_h)


def _bundle_to_studio_payload(
    bundle: WorldBundle,
    stride: int = 5,
    max_points: int = 135_000,
    proxy_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pts, cols = bundle.build_point_cloud(stride=stride, max_points=max_points)
    # Round positions to 3 decimals for compact JSON
    pos_flat = np.round(pts, 3).flatten().tolist()
    col_flat = cols.flatten().tolist()

    frames_out = []
    grid_w, grid_h = 192, 108
    for fr in bundle.frames:
        d_small = np.array(
            Image.fromarray(np.nan_to_num(fr.depth, nan=12.0, posinf=12.0, neginf=0.5).astype(np.float32)).resize((grid_w, grid_h), Image.BILINEAR),
            dtype=np.float32,
        )
        frames_out.append({
            "id": fr.frame_id,
            "roomName": fr.room_name,
            "thumb": _encode_thumb_b64(fr.rgb),
            "rgbTexture": _encode_thumb_b64(fr.rgb, thumb_w=1152, thumb_h=648),
            "depthPreview": _encode_depth_preview_b64(fr.depth),
            "gridW": grid_w,
            "gridH": grid_h,
            "depthGrid": np.round(d_small, 3).flatten().tolist(),
            "intrinsics": fr.intrinsics.to_dict(),
            "extrinsics": fr.extrinsics.to_dict(),
        })

    rooms_out = []
    for rm in bundle.rooms:
        rooms_out.append({
            "name": rm.name,
            "verified": rm.verified,
            "polygon": rm.room_shell.floor_polygon_xz,
            "furniture": [f.model_dump() for f in rm.furniture],
        })

    proxy_mesh = proxy_override
    if proxy_mesh is None and bundle.rooms:
        proxy_mesh, _, _ = build_proxy_payload(bundle, atlas_size=1024)
    elif proxy_mesh is None and bundle.frames:
        # Automatically wrap single-image sessions in a watertight room shell if not overridden
        primary = next((f for f in bundle.frames if "primary" in f.frame_id), None)
        if primary is not None or len(bundle.frames) == 1:
            hero = primary or bundle.frames[0]
            proxy_mesh, _ = build_single_image_proxy_mesh(
                hero.rgb, hero.depth, hero.intrinsics, hero.extrinsics
            )

    return {
        "sceneId": bundle.scene_id,
        "title": bundle.title,
        "numPoints": int(len(pts)),
        "positions": pos_flat,
        "colors": col_flat,
        "frames": frames_out,
        "rooms": rooms_out,
        "proxyMesh": proxy_mesh,
    }


def generate_world_studio_html(
    apartment_zip: str | Path = "data/apartment_world_viewfinder.zip",
    reference_zip: str | Path | None = "assets/reference/viewfinder-2026-11-27-05-24-08.zip",
    plan_image: str | Path | None = "assets/reference/2D-Plans-Intro.jpg",
    output_html: str | Path = "data/world_studio.html",
) -> Path:
    worlds: dict[str, Any] = {}

    apt_bundle = WorldBundle.from_viewfinder_zip(apartment_zip)
    worlds["apartment"] = _bundle_to_studio_payload(apt_bundle, stride=5, max_points=140_000)

    if reference_zip is not None and Path(reference_zip).exists():
        ref_bundle = WorldBundle.from_viewfinder_zip(reference_zip)
        worlds["worldlabs_ref"] = _bundle_to_studio_payload(ref_bundle, stride=4, max_points=140_000)

    plan_b64 = ""
    if plan_image is not None and Path(plan_image).exists():
        img = Image.open(plan_image).convert("RGB")
        img.thumbnail((640, 400), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        plan_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Viewfinder 3D World Studio • Full Apartment World Model</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b0d12;
      color: #e5e7eb;
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    /* Viewfinder Top Toolbar */
    .topbar {{
      height: 48px;
      background: #11141c;
      border-bottom: 1px solid #232836;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 14px;
      gap: 10px;
      z-index: 30;
    }}
    .tb-group {{ display: flex; align-items: center; gap: 8px; }}
    .logo {{
      font-weight: 700;
      font-size: 0.9rem;
      color: #f3f4f6;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .badge-verified {{
      background: rgba(16, 185, 129, 0.14);
      color: #34d399;
      border: 1px solid rgba(52, 211, 153, 0.35);
      border-radius: 999px;
      padding: 2px 9px;
      font-size: 0.72rem;
      font-weight: 600;
    }}
    .tb-btn {{
      background: #1a1f2b;
      border: 1px solid #2b3245;
      color: #d1d5db;
      padding: 5px 11px;
      border-radius: 7px;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s;
    }}
    .tb-btn:hover {{ background: #242b3b; color: #fff; }}
    .tb-btn.active {{
      background: #4f46e5;
      border-color: #6366f1;
      color: #fff;
    }}
    .tb-slider {{
      display: flex;
      align-items: center;
      gap: 6px;
      background: #1a1f2b;
      border: 1px solid #2b3245;
      border-radius: 7px;
      padding: 4px 10px;
      font-size: 0.75rem;
      color: #9ca3af;
    }}
    .tb-slider input {{ width: 70px; accent-color: #6366f1; }}

    /* 3D Viewport */
    .stage {{
      position: relative;
      flex: 1;
      background: #080a0f;
      overflow: hidden;
    }}
    #canvasHost {{ width: 100%; height: 100%; }}

    .hud-overlay {{
      position: absolute;
      top: 12px;
      left: 14px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      pointer-events: none;
    }}
    .hud-chip {{
      background: rgba(17, 20, 28, 0.85);
      border: 1px solid #2b3245;
      backdrop-filter: blur(8px);
      padding: 5px 11px;
      border-radius: 7px;
      font-size: 0.75rem;
      color: #cbd5e1;
    }}
    .hud-chip strong {{ color: #818cf8; }}

    /* Floating 2D Floor Plan & Depth Inspector */
    .plan-drawer {{
      position: absolute;
      top: 12px;
      right: 14px;
      width: 280px;
      background: rgba(17, 20, 28, 0.92);
      border: 1px solid #2b3245;
      border-radius: 10px;
      overflow: hidden;
      z-index: 20;
    }}
    .plan-head {{
      padding: 7px 11px;
      font-size: 0.76rem;
      font-weight: 700;
      color: #a5b4fc;
      background: #161b26;
      display: flex;
      justify-content: space-between;
      cursor: pointer;
    }}
    .plan-body {{ padding: 8px; }}
    .plan-body img {{ width: 100%; border-radius: 6px; display: block; }}
    .depth-caption {{ font-size: 0.7rem; color: #9ca3af; margin-top: 6px; }}

    /* Bottom Spatial Context Filmstrip (World Labs Viewfinder style) */
    .filmstrip-panel {{
      height: 128px;
      background: #11141c;
      border-top: 1px solid #232836;
      padding: 8px 14px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      z-index: 30;
    }}
    .filmstrip-meta {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 0.78rem;
      color: #9ca3af;
    }}
    .filmstrip-meta strong {{ color: #f3f4f6; }}
    .frames-row {{
      display: flex;
      gap: 10px;
      overflow-x: auto;
      padding-bottom: 4px;
    }}
    .frame-card {{
      position: relative;
      flex: 0 0 144px;
      height: 82px;
      border-radius: 8px;
      overflow: hidden;
      border: 2px solid #262c3a;
      cursor: pointer;
      transition: border-color 0.15s, transform 0.15s;
      background: #0b0d12;
    }}
    .frame-card:hover {{ border-color: #6366f1; transform: translateY(-1px); }}
    .frame-card.active {{ border-color: #818cf8; box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.35); }}
    .frame-card img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
    .frame-label {{
      position: absolute;
      bottom: 0;
      left: 0;
      right: 0;
      background: linear-gradient(transparent, rgba(0, 0, 0, 0.88));
      padding: 10px 6px 3px;
      font-size: 0.68rem;
      font-weight: 600;
      color: #f3f4f6;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <div class="tb-group">
      <div class="logo">
        <span>🌐 Viewfinder 3D World Studio</span>
        <span class="badge-verified" id="badgeStatus">✓ Full Apartment World</span>
      </div>
      <button class="tb-btn active" id="btnWorldApt" onclick="selectWorld('apartment')">🏢 Full Apartment (2D Plan → World)</button>
      <button class="tb-btn" id="btnWorldRef" onclick="selectWorld('worldlabs_ref')" style="display:none;">✨ World Labs Atlas Ref</button>
    </div>

    <div class="tb-group">
      <button class="tb-btn active" id="btnModeOrbit" onclick="setNavMode('orbit')">Orbit</button>
      <button class="tb-btn" id="btnModeWalk" onclick="setNavMode('walk')">Walk (WASD)</button>
      <button class="tb-btn active" id="btnFrustums" onclick="toggleFrustums()">Cameras</button>
      <button class="tb-btn" id="btnMesh" onclick="toggleArchMesh()">3D Mesh</button>
      <div class="tb-slider">
        <span>FOV</span>
        <input type="range" id="fovSlider" min="42" max="90" value="64" oninput="updateFov(this.value)" />
        <span id="fovVal">64°</span>
      </div>
      <div class="tb-slider">
        <span>Splat</span>
        <input type="range" id="ptSlider" min="1" max="8" step="0.5" value="3.0" oninput="updatePointSize(this.value)" />
      </div>
    </div>
  </div>

  <div class="stage">
    <div id="canvasHost"></div>

    <div class="hud-overlay">
      <div class="hud-chip"><strong>World:</strong> <span id="lblWorldTitle">-</span></div>
      <div class="hud-chip"><strong>Splats / Points:</strong> <span id="lblPts">0</span> • <strong>Controls:</strong> <span id="lblControls">Left Drag Orbit • Right Drag Pan • Scroll Zoom</span></div>
    </div>

    <div class="plan-drawer" id="planDrawer">
      <div class="plan-head" onclick="togglePlanDrawer()">
        <span>📐 2D Plan & Depth Inspector</span>
        <span id="planChevron">▼</span>
      </div>
      <div class="plan-body" id="planBody">
        <img id="planImg" src="{plan_b64}" alt="2D Floor Plan" style="margin-bottom:6px;" />
        <img id="depthImg" src="" alt="Metric Depth EXR Preview" />
        <div class="depth-caption" id="depthCaption">Active Frame Metric Depth (.exr)</div>
      </div>
    </div>
  </div>

  <div class="filmstrip-panel">
    <div class="filmstrip-meta">
      <div><strong>Spatial Context</strong> &nbsp;<span id="lblFrameCount">1 of 8</span> &nbsp;•&nbsp; <span>1280 × 720</span> &nbsp;•&nbsp; <span id="lblActiveRoom">-</span></div>
      <div>Click any frame or 3D camera frustum to fly inside that room</div>
    </div>
    <div class="frames-row" id="framesRow"></div>
  </div>

  <script>
    const WORLDS = {json.dumps(worlds)};
    let activeWorldKey = 'apartment';
    let scene, camera, renderer, orbit;
    let worldGroup = new THREE.Group();
    let frustumGroup = new THREE.Group();
    let archGroup = new THREE.Group();
    let pointsMat = null;
    let showFrustums = true;
    let showArchMesh = false;
    let navMode = 'orbit';
    let activeFrameIdx = 0;

    // Walk mode state
    let keys = {{}};
    let isDragging = false, prevX = 0, prevY = 0;
    let yaw = 0, pitch = 0;

    function init() {{
      if (WORLDS.worldlabs_ref) {{
        document.getElementById('btnWorldRef').style.display = 'inline-block';
      }}

      const host = document.getElementById('canvasHost');
      scene = new THREE.Scene();
      scene.background = new THREE.Color(0x080a0f);

      const grid = new THREE.GridHelper(30, 30, 0x262d3d, 0x161a24);
      scene.add(grid);
      const axes = new THREE.AxesHelper(1.0);
      scene.add(axes);

      scene.add(worldGroup);
      scene.add(frustumGroup);
      scene.add(archGroup);

      const ambient = new THREE.AmbientLight(0xffffff, 0.85);
      scene.add(ambient);
      const dir = new THREE.DirectionalLight(0xfffbeb, 0.7);
      dir.position.set(8, 12, 8);
      scene.add(dir);

      camera = new THREE.PerspectiveCamera(64, host.clientWidth / host.clientHeight, 0.05, 120);
      renderer = new THREE.WebGLRenderer({{ antialias: true, powerPreference: 'high-performance' }});
      renderer.setSize(host.clientWidth, host.clientHeight);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      host.appendChild(renderer.domElement);

      orbit = new THREE.OrbitControls(camera, renderer.domElement);
      orbit.enableDamping = true;
      orbit.dampingFactor = 0.07;

      setupInput(host);
      selectWorld('apartment');
      animate();

      window.addEventListener('resize', () => {{
        camera.aspect = host.clientWidth / host.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(host.clientWidth, host.clientHeight);
      }});
    }}

    function createSplatSprite() {{
      const c = document.createElement('canvas');
      c.width = 32; c.height = 32;
      const ctx = c.getContext('2d');
      const g = ctx.createRadialGradient(16, 16, 2, 16, 16, 16);
      g.addColorStop(0, 'rgba(255,255,255,1)');
      g.addColorStop(0.65, 'rgba(255,255,255,0.85)');
      g.addColorStop(1, 'rgba(255,255,255,0)');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, 32, 32);
      return new THREE.CanvasTexture(c);
    }}
    const splatTex = createSplatSprite();

    function selectWorld(key) {{
      activeWorldKey = key;
      document.getElementById('btnWorldApt').classList.toggle('active', key === 'apartment');
      document.getElementById('btnWorldRef').classList.toggle('active', key === 'worldlabs_ref');
      document.getElementById('planImg').style.display = (key === 'apartment' && "{plan_b64}") ? 'block' : 'none';

      const w = WORLDS[key];
      document.getElementById('lblWorldTitle').textContent = w.title;
      document.getElementById('lblPts').textContent = w.numPoints.toLocaleString();
      document.getElementById('badgeStatus').textContent = key === 'apartment'
        ? '✓ 5 Verified Rooms • 2D Plan → 3D World'
        : '✓ World Labs Atlas Export (.exr + cameras.json)';

      // Clear previous point cloud
      while (worldGroup.children.length) worldGroup.remove(worldGroup.children[0]);
      while (frustumGroup.children.length) frustumGroup.remove(frustumGroup.children[0]);
      while (archGroup.children.length) archGroup.remove(archGroup.children[0]);

      // Build Point Cloud / Splat geometry
      const geo = new THREE.BufferGeometry();
      const pos = new Float32Array(w.positions);
      const col = new Float32Array(w.colors.length);
      for (let i = 0; i < w.colors.length; i++) col[i] = w.colors[i] / 255.0;
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(col, 3));

      const ptSize = parseFloat(document.getElementById('ptSlider').value) * 0.015;
      pointsMat = new THREE.PointsMaterial({{
        size: ptSize,
        map: splatTex,
        alphaTest: 0.15,
        transparent: true,
        vertexColors: true,
        sizeAttenuation: true,
      }});
      const ptsMesh = new THREE.Points(geo, pointsMat);
      worldGroup.add(ptsMesh);

      // Build Camera Frustums
      w.frames.forEach((fr, idx) => {{
        const fg = new THREE.Group();
        const p = fr.extrinsics.position;
        const q = fr.extrinsics.quaternion;
        fg.position.set(p[0], p[1], p[2]);
        fg.quaternion.set(q[0], q[1], q[2], q[3]);

        // Wireframe pyramid along -Z
        const pts = [
          0, 0, 0,  -0.25,  0.14, -0.35,
          0, 0, 0,   0.25,  0.14, -0.35,
          0, 0, 0,   0.25, -0.14, -0.35,
          0, 0, 0,  -0.25, -0.14, -0.35,
          -0.25,  0.14, -0.35,  0.25,  0.14, -0.35,
           0.25,  0.14, -0.35,  0.25, -0.14, -0.35,
           0.25, -0.14, -0.35, -0.25, -0.14, -0.35,
          -0.25, -0.14, -0.35, -0.25,  0.14, -0.35,
        ];
        const fGeo = new THREE.BufferGeometry();
        fGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
        const fMat = new THREE.LineBasicMaterial({{ color: idx === 0 ? 0x818cf8 : 0x38bdf8 }});
        fg.add(new THREE.LineSegments(fGeo, fMat));
        frustumGroup.add(fg);
      }});
      frustumGroup.visible = showFrustums;

      // Build optional 3D Architectural Mesh Overlay for apartment rooms
      if (w.rooms && w.rooms.length) {{
        w.rooms.forEach(rm => {{
          const poly = rm.polygon;
          for (let i = 0; i < poly.length; i++) {{
            const a = poly[i], b = poly[(i + 1) % poly.length];
            const dx = b[0] - a[0], dz = b[1] - a[1];
            const len = Math.hypot(dx, dz);
            const wall = new THREE.Mesh(
              new THREE.BoxGeometry(len, 2.8, 0.08),
              new THREE.MeshStandardMaterial({{ color: 0x94a3b8, transparent: true, opacity: 0.22, wireframe: false }})
            );
            wall.position.set(a[0] + dx / 2, 1.4, a[1] + dz / 2);
            wall.rotation.y = -Math.atan2(dz, dx);
            archGroup.add(wall);
          }}
          rm.furniture.forEach(item => {{
            const box = new THREE.Mesh(
              new THREE.BoxGeometry(item.width, item.height, item.depth),
              new THREE.MeshStandardMaterial({{ color: 0x6366f1, transparent: true, opacity: 0.38 }})
            );
            box.position.set(item.x, item.y + item.height / 2, item.z);
            box.rotation.y = THREE.MathUtils.degToRad(-item.yaw_deg);
            archGroup.add(box);
          }});
        }});
      }}
      archGroup.visible = showArchMesh;

      // Populate Spatial Context Filmstrip
      const row = document.getElementById('framesRow');
      row.innerHTML = '';
      w.frames.forEach((fr, idx) => {{
        const card = document.createElement('div');
        card.className = 'frame-card' + (idx === 0 ? ' active' : '');
        card.onclick = () => focusFrame(idx);
        card.innerHTML = `<img src="${{fr.thumb}}" /><div class="frame-label">${{idx + 1}}. ${{fr.roomName}}</div>`;
        row.appendChild(card);
      }});

      focusFrame(0);
    }}

    function focusFrame(idx) {{
      activeFrameIdx = idx;
      const w = WORLDS[activeWorldKey];
      const fr = w.frames[idx];
      if (!fr) return;

      document.querySelectorAll('.frame-card').forEach((el, i) => el.classList.toggle('active', i === idx));
      document.getElementById('lblFrameCount').textContent = `${{idx + 1}} of ${{w.frames.length}}`;
      document.getElementById('lblActiveRoom').textContent = fr.roomName;
      document.getElementById('depthImg').src = fr.depthPreview;
      document.getElementById('depthCaption').textContent = `Metric Depth (.exr) — ${{fr.roomName}}`;

      const p = fr.extrinsics.position;
      const q = fr.extrinsics.quaternion;
      const quat = new THREE.Quaternion(q[0], q[1], q[2], q[3]);
      const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(quat);

      camera.position.set(p[0], p[1], p[2]);
      if (navMode === 'orbit') {{
        orbit.target.set(p[0] + forward.x * 2.5, p[1] + forward.y * 2.5, p[2] + forward.z * 2.5);
        orbit.update();
      }} else {{
        const euler = new THREE.Euler().setFromQuaternion(quat, 'YXZ');
        yaw = euler.y;
        pitch = euler.x;
      }}
    }}

    function setNavMode(mode) {{
      navMode = mode;
      document.getElementById('btnModeOrbit').classList.toggle('active', mode === 'orbit');
      document.getElementById('btnModeWalk').classList.toggle('active', mode === 'walk');
      orbit.enabled = (mode === 'orbit');
      document.getElementById('lblControls').textContent = mode === 'orbit'
        ? 'Left Drag Orbit • Right Drag Pan • Scroll Zoom'
        : 'WASD / Arrows Move • Drag to Look 360°';
      if (mode === 'walk') {{
        const euler = new THREE.Euler().setFromQuaternion(camera.quaternion, 'YXZ');
        yaw = euler.y;
        pitch = euler.x;
      }}
    }}

    function toggleFrustums() {{
      showFrustums = !showFrustums;
      frustumGroup.visible = showFrustums;
      document.getElementById('btnFrustums').classList.toggle('active', showFrustums);
    }}

    function toggleArchMesh() {{
      showArchMesh = !showArchMesh;
      archGroup.visible = showArchMesh;
      document.getElementById('btnMesh').classList.toggle('active', showArchMesh);
    }}

    function updateFov(val) {{
      document.getElementById('fovVal').textContent = val + '°';
      camera.fov = parseFloat(val);
      camera.updateProjectionMatrix();
    }}

    function updatePointSize(val) {{
      if (pointsMat) pointsMat.size = parseFloat(val) * 0.015;
    }}

    function togglePlanDrawer() {{
      const b = document.getElementById('planBody');
      const c = document.getElementById('planChevron');
      const hidden = b.style.display === 'none';
      b.style.display = hidden ? 'block' : 'none';
      c.textContent = hidden ? '▼' : '▲';
    }}

    function setupInput(host) {{
      window.addEventListener('keydown', e => keys[e.code] = true);
      window.addEventListener('keyup', e => keys[e.code] = false);
      host.addEventListener('mousedown', e => {{
        if (navMode === 'walk') {{ isDragging = true; prevX = e.clientX; prevY = e.clientY; }}
      }});
      window.addEventListener('mouseup', () => isDragging = false);
      window.addEventListener('mousemove', e => {{
        if (navMode === 'walk' && isDragging) {{
          yaw -= (e.clientX - prevX) * 0.003;
          pitch = Math.max(-1.2, Math.min(1.2, pitch - (e.clientY - prevY) * 0.003));
          prevX = e.clientX; prevY = e.clientY;
        }}
      }});
    }}

    function animate() {{
      requestAnimationFrame(animate);
      if (navMode === 'walk') {{
        const speed = 0.06;
        const fwd = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
        const right = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
        if (keys['KeyW'] || keys['ArrowUp']) camera.position.addScaledVector(fwd, speed);
        if (keys['KeyS'] || keys['ArrowDown']) camera.position.addScaledVector(fwd, -speed);
        if (keys['KeyA'] || keys['ArrowLeft']) camera.position.addScaledVector(right, -speed);
        if (keys['KeyD'] || keys['ArrowRight']) camera.position.addScaledVector(right, speed);
        camera.quaternion.setFromEuler(new THREE.Euler(pitch, yaw, 0, 'YXZ'));
      }} else {{
        orbit.update();
      }}
      renderer.render(scene, camera);
    }}

    init();
  </script>
</body>
</html>"""

    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = generate_world_studio_html()
    print(f"Generated Viewfinder 3D World Studio at {p} ({p.stat().st_size} bytes)")
