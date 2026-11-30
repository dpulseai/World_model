import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  ArrowLeft,
  Sparkles,
  Palette,
  Camera,
  Grid3X3,
  Box,
  CircleDot,
  Navigation,
  Move3D,
  Download,
  Film,
  Plus,
  Upload,
  Wand2,
  RotateCw,
  MoveHorizontal,
  Loader2,
  AlertCircle,
} from 'lucide-react';
import { useAtlasStore } from '../../store/useAtlasStore';
import {
  customizeWorldStyle,
  editWorldFurniture,
  generateWorld,
  getExportGlbUrl,
  getExportZipUrl,
  getFlythroughGifUrl,
  getLayoutJsonUrl,
  renderCameraPathGif,
  renderWorldPhotoreal,
} from '../../api/worldsApi';
import type {
  CameraKeyframe,
  ProxyBufferPart,
  WorldFrame,
  WorldGenMode,
  WorldPayload,
} from '../../types/atlas';
import { ATLAS_TOOLS } from '../../data/atlasTools';
import { ToolIcon } from './AtlasSidebar';

function createSplatSprite(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 32;
  c.height = 32;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(16, 16, 2, 16, 16, 16);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.65, 'rgba(255,255,255,0.85)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 32, 32);
  return new THREE.CanvasTexture(c);
}

function buildProxyBufferMesh(part: ProxyBufferPart | undefined, mat: THREE.Material) {
  if (!part || !part.positions || part.positions.length === 0) return null;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(part.positions, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(part.normals, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(part.uvs, 2));
  g.setIndex(part.indices);
  return new THREE.Mesh(g, mat);
}

function buildTexturedDepthMesh(fr: WorldFrame) {
  const gw = fr.gridW;
  const gh = fr.gridH;
  const d = fr.depthGrid;
  if (!gw || !gh || !d || !fr.rgbTexture) return null;

  const intr = fr.intrinsics;
  const sx = intr.width / gw;
  const sy = intr.height / gh;
  const p = fr.extrinsics.position;
  const q = fr.extrinsics.quaternion;
  const quat = new THREE.Quaternion(q[0], q[1], q[2], q[3]);
  const posVec = new THREE.Vector3(p[0], p[1], p[2]);

  const positions = new Float32Array(gw * gh * 3);
  const uvs = new Float32Array(gw * gh * 2);
  const tmp = new THREE.Vector3();

  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const idx = y * gw + x;
      const z = Math.min(11.5, Math.max(0.2, d[idx]));
      const u = (x + 0.5) * sx;
      const v = (y + 0.5) * sy;
      tmp
        .set(((u - intr.cx) * z) / intr.fx, -((v - intr.cy) * z) / intr.fy, -z)
        .applyQuaternion(quat)
        .add(posVec);

      positions[idx * 3] = tmp.x;
      positions[idx * 3 + 1] = tmp.y;
      positions[idx * 3 + 2] = tmp.z;
      uvs[idx * 2] = x / (gw - 1);
      uvs[idx * 2 + 1] = 1.0 - y / (gh - 1);
    }
  }

  const interiorIndices: number[] = [];
  const ceilingIndices: number[] = [];
  for (let y = 0; y < gh - 1; y++) {
    for (let x = 0; x < gw - 1; x++) {
      const a = y * gw + x;
      const b = a + 1;
      const c = a + gw;
      const e = c + 1;
      const da = d[a],
        db = d[b],
        dc = d[c],
        de = d[e];

      if (Math.max(da, db, dc) < 11.8) {
        const maxY1 = Math.max(positions[a * 3 + 1], positions[b * 3 + 1], positions[c * 3 + 1]);
        if (maxY1 > 2.55) ceilingIndices.push(a, c, b);
        else interiorIndices.push(a, c, b);
      }
      if (Math.max(db, dc, de) < 11.8) {
        const maxY2 = Math.max(positions[b * 3 + 1], positions[c * 3 + 1], positions[e * 3 + 1]);
        if (maxY2 > 2.55) ceilingIndices.push(b, c, e);
        else interiorIndices.push(b, c, e);
      }
    }
  }

  const tex = new THREE.TextureLoader().load(fr.rgbTexture);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;

  const geoInt = new THREE.BufferGeometry();
  geoInt.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geoInt.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geoInt.setIndex(interiorIndices);
  const matInt = new THREE.MeshBasicMaterial({
    map: tex,
    side: THREE.FrontSide,
    polygonOffset: true,
    polygonOffsetFactor: 0,
    polygonOffsetUnits: 1,
  });
  const interiorMesh = new THREE.Mesh(geoInt, matInt);
  interiorMesh.userData = { camPos: new THREE.Vector3(p[0], p[1], p[2]) };

  const geoCeil = new THREE.BufferGeometry();
  geoCeil.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geoCeil.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geoCeil.setIndex(ceilingIndices);
  const matCeil = new THREE.MeshBasicMaterial({
    map: tex,
    side: THREE.FrontSide,
    polygonOffset: true,
    polygonOffsetFactor: 0,
    polygonOffsetUnits: 1,
  });
  const ceilingMesh = new THREE.Mesh(geoCeil, matCeil);
  ceilingMesh.userData = { camPos: new THREE.Vector3(p[0], p[1], p[2]) };

  return { interiorMesh, ceilingMesh };
}

interface AtlasStudioViewProps {
  initialGenMode?: WorldGenMode;
  onRefreshSessions: () => Promise<void>;
}

export const AtlasStudioView: React.FC<AtlasStudioViewProps> = ({
  initialGenMode,
  onRefreshSessions,
}) => {
  const {
    theme,
    activeTool,
    activeSession,
    setActiveSession,
    setActivePage,
    styles,
    pushActivity,
  } = useAtlasStore();

  // Generator state
  const defaultMode: WorldGenMode =
    initialGenMode || (activeTool === 'viewfinder' ? 'image_prompt' : 'plan_2d_prompt');
  const [genMode, setGenMode] = useState<WorldGenMode>(defaultMode);
  const [prompt, setPrompt] = useState('');
  const [stylePreset, setStylePreset] = useState(
    activeSession?.metadata.style_preset || 'modern_luxury'
  );
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [filePreview, setFilePreview] = useState<string | null>(null);
  const [showBuilder, setShowBuilder] = useState(!activeSession);
  const [isBusy, setIsBusy] = useState(false);
  const [busyLabel, setBusyLabel] = useState('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // 3D Viewport state
  const [navMode, setNavMode] = useState<'orbit' | 'walk'>('orbit');
  const [showSolid, setShowSolid] = useState(true);
  const [showSplats, setShowSplats] = useState(false);
  const [showCams, setShowCams] = useState(false);
  const [showGrid, setShowGrid] = useState(false);
  const [activeFrameIdx, setActiveFrameIdx] = useState(0);
  const [cameraKeys, setCameraKeys] = useState<CameraKeyframe[]>([]);
  const [hudText, setHudText] = useState('Ready');
  const sofaDirRef = useRef(1);

  // Three.js refs
  const hostRef = useRef<HTMLDivElement | null>(null);
  const threeRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    orbit: OrbitControls;
    worldGroup: THREE.Group;
    solidGroup: THREE.Group;
    ceilingGroup: THREE.Group;
    frustumGroup: THREE.Group;
    gridHelper: THREE.GridHelper;
    isProxyScene: boolean;
    navMode: 'orbit' | 'walk';
    showSolid: boolean;
    yaw: number;
    pitch: number;
  } | null>(null);

  useEffect(() => {
    if (activeSession?.metadata.style_preset) {
      setStylePreset(activeSession.metadata.style_preset);
    }
    setShowBuilder(!activeSession);
  }, [activeSession?.metadata.session_id]);

  // Initialize Three.js once when studio mounts
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(theme === 'dark' ? 0x0b0f17 : 0xeef1f6);

    const gridHelper = new THREE.GridHelper(
      30,
      30,
      theme === 'dark' ? 0x262d3d : 0xcbd5e1,
      theme === 'dark' ? 0x161a24 : 0xe2e8f0
    );
    gridHelper.visible = showGrid;
    scene.add(gridHelper);

    const worldGroup = new THREE.Group();
    const solidGroup = new THREE.Group();
    const ceilingGroup = new THREE.Group();
    const frustumGroup = new THREE.Group();
    scene.add(worldGroup, solidGroup, ceilingGroup, frustumGroup);
    scene.add(new THREE.AmbientLight(0xffffff, 1.0));

    const camera = new THREE.PerspectiveCamera(
      64,
      Math.max(1, host.clientWidth) / Math.max(1, host.clientHeight),
      0.05,
      120
    );
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(host.clientWidth, host.clientHeight);
    host.appendChild(renderer.domElement);

    const orbit = new OrbitControls(camera, renderer.domElement);
    orbit.enableDamping = true;

    const state = {
      scene,
      camera,
      renderer,
      orbit,
      worldGroup,
      solidGroup,
      ceilingGroup,
      frustumGroup,
      gridHelper,
      isProxyScene: false,
      navMode: 'orbit' as 'orbit' | 'walk',
      showSolid: true,
      yaw: 0,
      pitch: 0,
    };
    threeRef.current = state;

    const keys: Record<string, boolean> = {};
    let isDragging = false;
    let prevX = 0;
    let prevY = 0;

    const onKeyDown = (e: KeyboardEvent) => {
      keys[e.code] = true;
    };
    const onKeyUp = (e: KeyboardEvent) => {
      keys[e.code] = false;
    };
    const onMouseDown = (e: MouseEvent) => {
      if (state.navMode === 'walk') {
        isDragging = true;
        prevX = e.clientX;
        prevY = e.clientY;
      }
    };
    const onMouseUp = () => {
      isDragging = false;
    };
    const onMouseMove = (e: MouseEvent) => {
      if (state.navMode === 'walk' && isDragging) {
        state.yaw -= (e.clientX - prevX) * 0.003;
        state.pitch = Math.max(-1.2, Math.min(1.2, state.pitch - (e.clientY - prevY) * 0.003));
        prevX = e.clientX;
        prevY = e.clientY;
      }
    };

    const resizeObserver = new ResizeObserver(() => {
      if (!host) return;
      camera.aspect = Math.max(1, host.clientWidth) / Math.max(1, host.clientHeight);
      camera.updateProjectionMatrix();
      renderer.setSize(host.clientWidth, host.clientHeight);
    });
    resizeObserver.observe(host);

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    host.addEventListener('mousedown', onMouseDown);
    window.addEventListener('mouseup', onMouseUp);
    window.addEventListener('mousemove', onMouseMove);

    let rafId = 0;
    let lastSortTs = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      if (state.navMode === 'walk') {
        const spd = 0.06;
        const fwd = new THREE.Vector3(-Math.sin(state.yaw), 0, -Math.cos(state.yaw));
        const right = new THREE.Vector3(Math.cos(state.yaw), 0, -Math.sin(state.yaw));
        if (keys['KeyW'] || keys['ArrowUp']) camera.position.addScaledVector(fwd, spd);
        if (keys['KeyS'] || keys['ArrowDown']) camera.position.addScaledVector(fwd, -spd);
        if (keys['KeyA'] || keys['ArrowLeft']) camera.position.addScaledVector(right, -spd);
        if (keys['KeyD'] || keys['ArrowRight']) camera.position.addScaledVector(right, spd);
        camera.quaternion.setFromEuler(new THREE.Euler(state.pitch, state.yaw, 0, 'YXZ'));
      } else {
        orbit.update();
      }

      const now = performance.now();
      if (!state.isProxyScene && now - lastSortTs > 220 && solidGroup.children.length > 0) {
        lastSortTs = now;
        updateMeshPriorities(-1);
      }
      ceilingGroup.visible = state.showSolid && camera.position.y < 2.68;
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      host.removeEventListener('mousedown', onMouseDown);
      window.removeEventListener('mouseup', onMouseUp);
      window.removeEventListener('mousemove', onMouseMove);
      orbit.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) {
        host.removeChild(renderer.domElement);
      }
      threeRef.current = null;
    };
  }, []);

  // Update Three.js background & grid on theme change
  useEffect(() => {
    const t = threeRef.current;
    if (!t) return;
    t.scene.background = new THREE.Color(theme === 'dark' ? 0x0b0f17 : 0xeef1f6);
    t.scene.remove(t.gridHelper);
    const nextGrid = new THREE.GridHelper(
      30,
      30,
      theme === 'dark' ? 0x262d3d : 0xcbd5e1,
      theme === 'dark' ? 0x161a24 : 0xe2e8f0
    );
    nextGrid.visible = showGrid;
    t.scene.add(nextGrid);
    t.gridHelper = nextGrid;
  }, [theme]);

  // Sync visibility toggles
  useEffect(() => {
    const t = threeRef.current;
    if (!t) return;
    t.showSolid = showSolid;
    t.solidGroup.visible = showSolid;
    t.worldGroup.visible = showSplats;
    t.frustumGroup.visible = showCams;
    t.gridHelper.visible = showGrid;
    t.navMode = navMode;
    t.orbit.enabled = navMode === 'orbit';
    if (navMode === 'walk') {
      const e = new THREE.Euler().setFromQuaternion(t.camera.quaternion, 'YXZ');
      t.yaw = e.y;
      t.pitch = e.x;
    }
  }, [showSolid, showSplats, showCams, showGrid, navMode]);

  const updateMeshPriorities = (activeIdx: number) => {
    const t = threeRef.current;
    if (!t) return;
    const camPos = t.camera.position;
    const dists = t.solidGroup.children.map((m, idx) => ({
      idx,
      d:
        !m.userData || !m.userData.camPos
          ? 9999
          : idx === activeIdx
          ? -1.0
          : (m.userData.camPos as THREE.Vector3).distanceTo(camPos),
    }));
    dists.sort((a, b) => a.d - b.d);
    dists.forEach((entry, rank) => {
      const im = t.solidGroup.children[entry.idx] as THREE.Mesh | undefined;
      const cm = t.ceilingGroup.children[entry.idx] as THREE.Mesh | undefined;
      if (im && im.material) {
        im.visible = rank === 0;
        const mat = im.material as THREE.MeshBasicMaterial;
        mat.polygonOffsetFactor = (rank - 4) * 2;
        mat.polygonOffsetUnits = (rank - 4) * 4;
        im.renderOrder = 20 - rank;
      }
      if (cm && cm.material) {
        cm.visible = rank === 0;
        const mat = cm.material as THREE.MeshBasicMaterial;
        mat.polygonOffsetFactor = (rank - 4) * 2;
        mat.polygonOffsetUnits = (rank - 4) * 4;
        cm.renderOrder = 20 - rank;
      }
    });
  };

  const focusFrame = (w: WorldPayload, idx: number) => {
    const t = threeRef.current;
    const fr = w.frames[idx];
    if (!t || !fr) return;
    setActiveFrameIdx(idx);
    const p = fr.extrinsics.position;
    const q = fr.extrinsics.quaternion;
    const quat = new THREE.Quaternion(q[0], q[1], q[2], q[3]);
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(quat);
    t.camera.position.set(p[0], p[1], p[2]);
    const modeType = w.proxyMesh?.modeType || '';
    const targetDist =
      modeType === 'panorama' ? 0.35 : modeType === 'single_image' ? 3.2 : 2.5;
    t.orbit.target.set(
      p[0] + fwd.x * targetDist,
      p[1] + fwd.y * targetDist,
      p[2] + fwd.z * targetDist
    );
    t.orbit.update();
    if (!t.isProxyScene) updateMeshPriorities(idx);
  };

  // Populate Three.js scene when activeSession changes
  useEffect(() => {
    const t = threeRef.current;
    if (!t || !activeSession) return;

    const w = activeSession.world;
    while (t.worldGroup.children.length) t.worldGroup.remove(t.worldGroup.children[0]);
    while (t.solidGroup.children.length) t.solidGroup.remove(t.solidGroup.children[0]);
    while (t.ceilingGroup.children.length) t.ceilingGroup.remove(t.ceilingGroup.children[0]);
    while (t.frustumGroup.children.length) t.frustumGroup.remove(t.frustumGroup.children[0]);

    // Splat point cloud
    const geo = new THREE.BufferGeometry();
    const pos = new Float32Array(w.positions);
    const col = new Float32Array(w.colors.length);
    for (let i = 0; i < w.colors.length; i++) col[i] = w.colors[i] / 255.0;
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const pointsMat = new THREE.PointsMaterial({
      size: 0.085,
      map: createSplatSprite(),
      alphaTest: 0.08,
      transparent: true,
      vertexColors: true,
    });
    t.worldGroup.add(new THREE.Points(geo, pointsMat));

    const hasProxy = Boolean(
      w.proxyMesh &&
        w.proxyMesh.interior &&
        w.proxyMesh.interior.positions &&
        w.proxyMesh.interior.positions.length > 0
    );
    t.isProxyScene = hasProxy;

    if (hasProxy && w.proxyMesh) {
      const atlasTex = new THREE.TextureLoader().load(w.proxyMesh.atlasTexture);
      atlasTex.minFilter = THREE.LinearFilter;
      atlasTex.magFilter = THREE.LinearFilter;
      const proxyMat = new THREE.MeshBasicMaterial({ map: atlasTex, side: THREE.FrontSide });
      const intMesh = buildProxyBufferMesh(w.proxyMesh.interior, proxyMat);
      const ceilMesh = buildProxyBufferMesh(w.proxyMesh.ceiling, proxyMat);
      if (intMesh) t.solidGroup.add(intMesh);
      if (ceilMesh) t.ceilingGroup.add(ceilMesh);
    } else {
      w.frames.forEach((fr) => {
        const res = buildTexturedDepthMesh(fr);
        if (res) {
          t.solidGroup.add(res.interiorMesh);
          t.ceilingGroup.add(res.ceilingMesh);
        }
      });
    }

    w.frames.forEach((fr) => {
      const fg = new THREE.Group();
      const p = fr.extrinsics.position;
      const q = fr.extrinsics.quaternion;
      fg.position.set(p[0], p[1], p[2]);
      fg.quaternion.set(q[0], q[1], q[2], q[3]);
      const pts = [
        0, 0, 0, -0.22, 0.12, -0.32, 0, 0, 0, 0.22, 0.12, -0.32, 0, 0, 0, 0.22, -0.12, -0.32, 0,
        0, 0, -0.22, -0.12, -0.32,
      ];
      const fGeo = new THREE.BufferGeometry();
      fGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
      fg.add(new THREE.LineSegments(fGeo, new THREE.LineBasicMaterial({ color: 0x10b981 })));
      t.frustumGroup.add(fg);
    });

    setHudText(
      `Points: ${w.numPoints.toLocaleString()} • ${activeSession.metadata.style_label}`
    );

    const hasRooms = Boolean(w.rooms && w.rooms.length > 0);
    const startIdx =
      w.proxyMesh?.modeType === 'single_image' && w.frames.length >= 2
        ? 1
        : w.frames.length >= 6 && hasRooms
        ? 5
        : 0;
    focusFrame(w, startIdx);
  }, [activeSession]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setSelectedFile(f);
    if (f.type.startsWith('image/')) {
      setFilePreview(URL.createObjectURL(f));
    } else {
      setFilePreview(null);
    }
  };

  const handleBuildWorld = async () => {
    setErrorMsg(null);
    setIsBusy(true);
    setBusyLabel('Generating 3D World...');
    try {
      const data = await generateWorld({
        mode: genMode,
        prompt,
        stylePreset,
        file: selectedFile,
      });
      setActiveSession(data);
      setShowBuilder(false);
      await onRefreshSessions();
      pushActivity({
        tool: activeTool,
        action: `Generated ${data.metadata.title}`,
        detail: `${data.metadata.num_frames} views • ${data.metadata.style_label}`,
        status: 'success',
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Generation failed';
      setErrorMsg(msg);
      pushActivity({
        tool: activeTool,
        action: 'World generation failed',
        detail: msg,
        status: 'error',
      });
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handleApplyStyle = async () => {
    if (!activeSession) return;
    setErrorMsg(null);
    setIsBusy(true);
    setBusyLabel('Applying interior style...');
    try {
      const data = await customizeWorldStyle(activeSession.metadata.session_id, stylePreset, prompt);
      setActiveSession(data);
      pushActivity({
        tool: 'relight',
        action: 'Applied interior style',
        detail: `${styles[stylePreset] || stylePreset}`,
        status: 'success',
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Style update failed');
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handleRenderPhotoreal = async () => {
    if (!activeSession) return;
    setErrorMsg(null);
    setIsBusy(true);
    setBusyLabel('Relighting on MI300X...');
    try {
      const data = await renderWorldPhotoreal(activeSession.metadata.session_id, prompt);
      setActiveSession(data);
      pushActivity({
        tool: 'relight',
        action: 'MI300X Photoreal Render',
        detail: activeSession.metadata.title,
        status: 'success',
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'MI300X render failed');
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handleNudgeFurniture = async (category: string, dx: number, dz: number, dyaw: number) => {
    if (!activeSession) return;
    setErrorMsg(null);
    setIsBusy(true);
    setBusyLabel('Verifying physics & re-rendering...');
    try {
      const effDx = category === 'sofa' ? dx * sofaDirRef.current : dx;
      if (category === 'sofa') sofaDirRef.current *= -1;
      const data = await editWorldFurniture(activeSession.metadata.session_id, {
        item_category: category,
        dx: effDx,
        dz,
        dyaw_deg: dyaw,
      });
      setActiveSession(data);
      if (data.edited_item) {
        const ei = data.edited_item;
        setHudText(`Edited ${ei.room} ${ei.category} → (${ei.x}m, ${ei.z}m, ${ei.yaw_deg}°) • Verified`);
      }
      pushActivity({
        tool: 'chisel',
        action: `Verified ${category} edit`,
        detail: 'Shapely geometric constraints passed (0 collisions)',
        status: 'success',
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Verifier rejected edit');
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handleInsertKey = () => {
    const t = threeRef.current;
    if (!t) return;
    setCameraKeys((prev) => [
      ...prev,
      {
        position: [t.camera.position.x, t.camera.position.y, t.camera.position.z],
        quaternion: [
          t.camera.quaternion.x,
          t.camera.quaternion.y,
          t.camera.quaternion.z,
          t.camera.quaternion.w,
        ],
      },
    ]);
  };

  const handleExportFlythrough = async () => {
    if (!activeSession) return;
    const sid = activeSession.metadata.session_id;
    if (cameraKeys.length >= 2) {
      setIsBusy(true);
      setBusyLabel('Rendering custom camera path GIF...');
      try {
        const blob = await renderCameraPathGif(sid, cameraKeys);
        window.open(URL.createObjectURL(blob), '_blank');
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'GIF export failed');
      } finally {
        setIsBusy(false);
        setBusyLabel('');
      }
      return;
    }
    window.open(getFlythroughGifUrl(sid), '_blank');
  };

  const hasRooms = Boolean(activeSession?.world.rooms && activeSession.world.rooms.length > 0);
  const toolInfo = ATLAS_TOOLS[activeTool];

  return (
    <div className="flex-1 flex flex-col overflow-hidden bg-atlas-bg">
      {/* Studio Action Toolbar */}
      <div className="px-4 py-2 border-b border-atlas-border bg-atlas-surface/80 backdrop-blur flex flex-wrap items-center justify-between gap-2 z-10">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setActivePage('home')}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text transition-colors"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Home
          </button>

          <button
            onClick={() => setShowBuilder((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
              showBuilder
                ? `${toolInfo.accentBgClass} ${toolInfo.accentBorderClass} text-atlas-text`
                : 'bg-atlas-card hover:bg-atlas-surfaceHover border-atlas-border text-atlas-text'
            }`}
          >
            <ToolIcon tool={activeTool} className="w-3.5 h-3.5" />
            <span>{showBuilder ? 'Hide Generator' : 'New / Generate'}</span>
          </button>

          {activeSession && (
            <span className="hidden sm:inline-block text-xs font-semibold text-atlas-text truncate max-w-[200px] pl-1">
              {activeSession.metadata.title}
            </span>
          )}
        </div>

        {/* Viewport & Tool Controls */}
        {activeSession && (
          <div className="flex flex-wrap items-center gap-1.5">
            <select
              value={stylePreset}
              onChange={(e) => setStylePreset(e.target.value)}
              className="px-2.5 py-1.5 rounded-lg text-xs bg-atlas-card border border-atlas-border text-atlas-text outline-none"
            >
              {Object.entries(styles).map(([k, label]) => (
                <option key={k} value={k}>
                  {label}
                </option>
              ))}
            </select>

            <button
              onClick={handleApplyStyle}
              disabled={isBusy}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text disabled:opacity-50"
            >
              <Palette className="w-3.5 h-3.5 text-pink-500" />
              Style
            </button>

            <button
              onClick={handleRenderPhotoreal}
              disabled={isBusy}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-amber-600 dark:text-amber-300 disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              Relight (MI300X)
            </button>

            <div className="h-4 w-px bg-atlas-border mx-0.5" />

            {/* Navigation */}
            <button
              onClick={() => setNavMode('orbit')}
              className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border ${
                navMode === 'orbit'
                  ? 'bg-teal-500/15 border-teal-500/40 text-teal-600 dark:text-teal-300'
                  : 'bg-atlas-card border-atlas-border text-atlas-muted hover:text-atlas-text'
              }`}
            >
              <Move3D className="w-3.5 h-3.5" />
              Orbit
            </button>
            <button
              onClick={() => setNavMode('walk')}
              className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border ${
                navMode === 'walk'
                  ? 'bg-teal-500/15 border-teal-500/40 text-teal-600 dark:text-teal-300'
                  : 'bg-atlas-card border-atlas-border text-atlas-muted hover:text-atlas-text'
              }`}
            >
              <Navigation className="w-3.5 h-3.5" />
              Walk
            </button>

            {/* Layer toggles */}
            <button
              onClick={() => setShowSolid((v) => !v)}
              className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs font-medium border ${
                showSolid
                  ? 'bg-indigo-500/15 border-indigo-500/40 text-indigo-600 dark:text-indigo-300'
                  : 'bg-atlas-card border-atlas-border text-atlas-muted'
              }`}
            >
              <Box className="w-3.5 h-3.5" />
              Solid
            </button>
            <button
              onClick={() => setShowSplats((v) => !v)}
              className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs font-medium border ${
                showSplats
                  ? 'bg-indigo-500/15 border-indigo-500/40 text-indigo-600 dark:text-indigo-300'
                  : 'bg-atlas-card border-atlas-border text-atlas-muted'
              }`}
            >
              <CircleDot className="w-3.5 h-3.5" />
              Splats
            </button>
            <button
              onClick={() => setShowCams((v) => !v)}
              className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs font-medium border ${
                showCams
                  ? 'bg-indigo-500/15 border-indigo-500/40 text-indigo-600 dark:text-indigo-300'
                  : 'bg-atlas-card border-atlas-border text-atlas-muted'
              }`}
            >
              <Camera className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setShowGrid((v) => !v)}
              className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs font-medium border ${
                showGrid
                  ? 'bg-indigo-500/15 border-indigo-500/40 text-indigo-600 dark:text-indigo-300'
                  : 'bg-atlas-card border-atlas-border text-atlas-muted'
              }`}
            >
              <Grid3X3 className="w-3.5 h-3.5" />
            </button>

            {hasRooms && (
              <>
                <div className="h-4 w-px bg-atlas-border mx-0.5" />
                <button
                  onClick={() => handleNudgeFurniture('sofa', 0.35, 0, 0)}
                  disabled={isBusy}
                  title="Shift Living Room Sofa +0.35m X, verify Shapely physics & re-render"
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text disabled:opacity-50"
                >
                  <MoveHorizontal className="w-3.5 h-3.5 text-teal-500" />
                  Move Sofa
                </button>
                <button
                  onClick={() => handleNudgeFurniture('dining_table', 0, 0, 90)}
                  disabled={isBusy}
                  title="Rotate Dining Table 90° & verify"
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text disabled:opacity-50"
                >
                  <RotateCw className="w-3.5 h-3.5 text-teal-500" />
                  Table
                </button>
              </>
            )}

            <div className="h-4 w-px bg-atlas-border mx-0.5" />

            <button
              onClick={handleInsertKey}
              className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text"
            >
              <Plus className="w-3.5 h-3.5" />
              Key ({cameraKeys.length})
            </button>
            <button
              onClick={handleExportFlythrough}
              disabled={isBusy}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text"
            >
              <Film className="w-3.5 h-3.5" />
              GIF
            </button>
            <a
              href={getExportGlbUrl(activeSession.metadata.session_id)}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text"
            >
              <Download className="w-3.5 h-3.5" />
              .glb
            </a>
            <a
              href={getExportZipUrl(activeSession.metadata.session_id)}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text"
            >
              <Download className="w-3.5 h-3.5" />
              .zip
            </a>
            <a
              href={getLayoutJsonUrl(activeSession.metadata.session_id)}
              target="_blank"
              rel="noreferrer"
              className="hidden lg:inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text"
            >
              JSON
            </a>
          </div>
        )}
      </div>

      {/* Main Stage */}
      <div className="flex-1 relative overflow-hidden">
        <div ref={hostRef} className="w-full h-full" />

        {/* HUD Chip */}
        {activeSession && (
          <div className="absolute top-3 left-3 px-3 py-1.5 rounded-full text-[11px] font-medium bg-atlas-surface/85 backdrop-blur border border-atlas-border text-atlas-text shadow-sm pointer-events-none">
            {hudText} • {navMode === 'walk' ? 'WASD + Drag' : 'Orbit'}
          </div>
        )}

        {/* Busy Overlay */}
        {isBusy && (
          <div className="absolute top-3 right-3 px-3.5 py-2 rounded-xl bg-atlas-surface/95 border border-amber-500/40 shadow-lg flex items-center gap-2 text-xs font-medium text-atlas-text z-20">
            <Loader2 className="w-4 h-4 animate-spin text-amber-500" />
            <span>{busyLabel}</span>
          </div>
        )}

        {/* Error Toast */}
        {errorMsg && (
          <div className="absolute bottom-4 right-4 max-w-sm px-3.5 py-2.5 rounded-xl bg-rose-500/15 border border-rose-500/40 backdrop-blur text-xs text-rose-600 dark:text-rose-300 flex items-start gap-2 z-30 shadow-lg">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <div className="flex-1">{errorMsg}</div>
            <button onClick={() => setErrorMsg(null)} className="font-bold opacity-70 hover:opacity-100">
              ×
            </button>
          </div>
        )}

        {/* World Generator Floating Card */}
        {showBuilder && (
          <div className="absolute inset-0 bg-atlas-bg/75 backdrop-blur-sm flex items-center justify-center p-4 z-20">
            <div className="w-full max-w-2xl rounded-2xl bg-atlas-surface border border-atlas-border shadow-2xl p-5 flex flex-col gap-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className={`w-9 h-9 rounded-xl flex items-center justify-center border ${toolInfo.accentBgClass} ${toolInfo.accentBorderClass}`}>
                    <ToolIcon tool={activeTool} className="w-4 h-4" />
                  </div>
                  <div>
                    <h2 className="text-base font-semibold text-atlas-text">
                      What do you want to build?
                    </h2>
                    <p className="text-xs text-atlas-muted">
                      {toolInfo.name} · {toolInfo.subtitle}
                    </p>
                  </div>
                </div>
                {activeSession && (
                  <button
                    onClick={() => setShowBuilder(false)}
                    className="px-2.5 py-1 rounded-lg text-xs text-atlas-muted hover:text-atlas-text hover:bg-atlas-surfaceHover"
                  >
                    Back to 3D View
                  </button>
                )}
              </div>

              {/* 5 Omni-Modal Input Pills */}
              <div className="flex flex-wrap gap-1.5">
                {(
                  [
                    { id: 'plan_2d_prompt', label: '2D Plan → 3D World' },
                    { id: 'image_prompt', label: 'Image + Prompt' },
                    { id: 'panorama_prompt', label: '360° Panorama' },
                    { id: 'video_prompt', label: 'Video + Prompt' },
                    { id: 'text_only', label: 'Text → World' },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    onClick={() => setGenMode(m.id)}
                    className={`px-3 py-1.5 rounded-full text-xs font-medium border transition-colors ${
                      genMode === m.id
                        ? 'bg-teal-500/15 border-teal-500/50 text-teal-600 dark:text-teal-300'
                        : 'bg-atlas-card border-atlas-border text-atlas-muted hover:text-atlas-text'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              {/* Upload + Prompt */}
              <div className="flex flex-col sm:flex-row gap-3">
                <label className="w-full sm:w-36 h-28 rounded-xl border border-dashed border-atlas-borderStrong hover:border-teal-500 bg-atlas-card flex flex-col items-center justify-center gap-1.5 cursor-pointer overflow-hidden relative shrink-0 transition-colors">
                  <input type="file" className="hidden" onChange={handleFileChange} />
                  {filePreview ? (
                    <img src={filePreview} alt="preview" className="w-full h-full object-cover" />
                  ) : (
                    <>
                      <Upload className="w-4 h-4 text-atlas-muted" />
                      <span className="text-[11px] font-medium text-atlas-muted text-center px-2">
                        {selectedFile ? selectedFile.name.slice(0, 16) : 'Upload Media'}
                      </span>
                    </>
                  )}
                </label>

                <textarea
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  rows={4}
                  placeholder="Describe your 3D interior world (e.g. Modern Luxury 2BHK apartment with warm oak parquet, floor-to-ceiling windows, and sunlit courtyard)..."
                  className="flex-1 rounded-xl bg-atlas-card border border-atlas-border focus:border-teal-500 p-3 text-sm text-atlas-text placeholder:text-atlas-subtle outline-none resize-none"
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-atlas-border">
                <div className="flex items-center gap-2">
                  <span className="text-xs text-atlas-muted">Interior Style:</span>
                  <select
                    value={stylePreset}
                    onChange={(e) => setStylePreset(e.target.value)}
                    className="px-2.5 py-1.5 rounded-lg text-xs bg-atlas-card border border-atlas-border text-atlas-text outline-none"
                  >
                    {Object.entries(styles).map(([k, label]) => (
                      <option key={k} value={k}>
                        {label}
                      </option>
                    ))}
                  </select>
                </div>

                <button
                  onClick={handleBuildWorld}
                  disabled={isBusy}
                  className={`inline-flex items-center gap-2 px-5 py-2 rounded-full text-xs font-semibold shadow-sm transition-all disabled:opacity-50 ${toolInfo.ctaButtonClass}`}
                >
                  {isBusy ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Wand2 className="w-3.5 h-3.5" />
                  )}
                  <span>{isBusy ? 'Building World...' : 'Build World →'}</span>
                </button>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Bottom Spatial Context Filmstrip */}
      {activeSession && activeSession.world.frames.length > 0 && (
        <div className="h-[104px] shrink-0 border-t border-atlas-border bg-atlas-surface px-4 py-2 flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-[11px] text-atlas-muted">
            <div>
              <strong className="text-atlas-text font-semibold">Spatial Context</strong>{' '}
              <span>
                {activeFrameIdx + 1} of {activeSession.world.frames.length}
              </span>{' '}
              ·{' '}
              <span className="text-atlas-text">
                {activeSession.world.frames[activeFrameIdx]?.roomName || '-'}
              </span>
            </div>
            <span>Click any frame to fly inside that room</span>
          </div>

          <div className="flex items-center gap-2 overflow-x-auto pb-1">
            {activeSession.world.frames.map((fr, idx) => (
              <button
                key={`${fr.roomName}-${idx}`}
                onClick={() => focusFrame(activeSession.world, idx)}
                className={`relative w-[108px] h-[58px] rounded-lg overflow-hidden shrink-0 border-2 transition-all ${
                  idx === activeFrameIdx
                    ? 'border-teal-500 shadow-sm'
                    : 'border-atlas-border hover:border-atlas-borderStrong opacity-80 hover:opacity-100'
                }`}
              >
                <img src={fr.thumb} alt={fr.roomName} className="w-full h-full object-cover" />
                <div className="absolute inset-x-0 bottom-0 px-1.5 py-0.5 bg-gradient-to-t from-black/85 to-transparent text-[10px] font-medium text-white truncate text-left">
                  {idx + 1}. {fr.roomName}
                </div>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
