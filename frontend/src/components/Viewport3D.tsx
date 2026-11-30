import { Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import {
  Grid,
  OrbitControls,
  TransformControls,
  useGLTF,
} from '@react-three/drei';
import * as THREE from 'three';
import { resolveAssetUrl } from '../api/client';
import { useStudioStore } from '../store/useStudioStore';
import { FurnitureItem } from '../types';
import { AlertCircle, RotateCcw, Move, RotateCw, Box, Eye } from 'lucide-react';

// ── Room Geometry Helper ───────────────────────────────────────────────────

function getRoomBounds(floorPolygon?: [number, number][]) {
  if (!floorPolygon || floorPolygon.length === 0) {
    return {
      minX: 0,
      maxX: 5,
      minZ: 0,
      maxZ: 5,
      cx: 2.5,
      cz: 2.5,
    };
  }
  const xs = floorPolygon.map((p) => p[0]);
  const zs = floorPolygon.map((p) => p[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minZ = Math.min(...zs);
  const maxZ = Math.max(...zs);
  return {
    minX,
    maxX,
    minZ,
    maxZ,
    cx: (minX + maxX) / 2,
    cz: (minZ + maxZ) / 2,
  };
}

// ── Room Shell Mesh Component ──────────────────────────────────────────────

interface RoomShellMeshProps {
  uri: string;
  showCeiling: boolean;
  ceilingHeight: number;
}

function RoomShellMesh({ uri, showCeiling, ceilingHeight }: RoomShellMeshProps) {
  const fullUrl = resolveAssetUrl(uri);
  const gltf = useGLTF(fullUrl);
  const { gl } = useThree();

  // Enable local clipping on WebGLRenderer so ceiling can be cleanly sliced off
  useEffect(() => {
    gl.localClippingEnabled = true;
  }, [gl]);

  // Plane normal pointing down (0, -1, 0) with distance constant ceilingHeight - 0.05m
  // Preserves walls & floor while cleanly slicing off ceiling in Dollhouse View
  const clipPlane = useMemo(
    () => new THREE.Plane(new THREE.Vector3(0, -1, 0), Math.max(ceilingHeight - 0.05, 0.1)),
    [ceilingHeight]
  );

  useEffect(() => {
    gltf.scene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.userData = { isRoomShell: true };

        if (mesh.material) {
          const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          materials.forEach((mat) => {
            // Requirement 2: Ensure DoubleSide so interior walls never disappear from inside
            mat.side = THREE.DoubleSide;
            // Requirement 1: Hide ceiling in Dollhouse View, show in Interior Render View
            mat.clippingPlanes = showCeiling ? [] : [clipPlane];
            mat.clipShadows = true;
            mat.needsUpdate = true;
          });
        }
      }
    });
  }, [gltf.scene, showCeiling, clipPlane]);

  return <primitive object={gltf.scene} />;
}

// ── Furniture Item Mesh Component ──────────────────────────────────────────

interface FurnitureMeshProps {
  item: FurnitureItem;
  isSelected: boolean;
  hasViolation: boolean;
  onSelect: () => void;
}

function FurnitureMesh({
  item,
  isSelected,
  hasViolation,
  onSelect,
}: FurnitureMeshProps) {
  const meshRef = useRef<THREE.Group>(null);
  const [modelError, setModelError] = useState(false);

  // Sync orientation with item.yaw_deg (clockwise rotation around +Y)
  const radYaw = THREE.MathUtils.degToRad(-item.yaw_deg);

  return (
    <group
      ref={meshRef}
      position={[item.x, item.y, item.z]}
      rotation={[0, radYaw, 0]}
      onClick={(e) => {
        e.stopPropagation();
        onSelect();
      }}
    >
      {/* If GLB URL is available and hasn't errored, load with Suspense fallback */}
      {item.glb_url && !modelError ? (
        <Suspense
          fallback={
            <FallbackBox
              item={item}
              isSelected={isSelected}
              hasViolation={hasViolation}
            />
          }
        >
          <GltfFurnitureModel
            url={item.glb_url}
            isSelected={isSelected}
            hasViolation={hasViolation}
            onError={() => setModelError(true)}
          />
        </Suspense>
      ) : (
        <FallbackBox
          item={item}
          isSelected={isSelected}
          hasViolation={hasViolation}
        />
      )}

      {/* Visual outline highlight when selected or violating */}
      {isSelected && (
        <mesh position={[0, item.height / 2, 0]} userData={{ isHelper: true }}>
          <boxGeometry
            args={[item.width + 0.04, item.height + 0.04, item.depth + 0.04]}
          />
          <meshBasicMaterial
            wireframe
            color={hasViolation ? '#ef4444' : '#3b82f6'}
            transparent
            opacity={0.8}
          />
        </mesh>
      )}
    </group>
  );
}

function GltfFurnitureModel({
  url,
  isSelected,
  hasViolation,
  onError,
}: {
  url: string;
  isSelected: boolean;
  hasViolation: boolean;
  onError: () => void;
}) {
  const fullUrl = resolveAssetUrl(url);
  try {
    const { scene } = useGLTF(fullUrl);

    useEffect(() => {
      scene.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const mesh = obj as THREE.Mesh;
          mesh.castShadow = true;
          mesh.receiveShadow = true;

          // Clone material to tint red on collision violation
          if (mesh.material) {
            const mat = (mesh.material as THREE.MeshStandardMaterial).clone();
            if (hasViolation) {
              mat.color.set('#ef4444');
              mat.emissive.set('#7f1d1d');
            } else if (isSelected) {
              mat.emissive.set('#1e3a8a');
            } else {
              mat.emissive.set('#000000');
            }
            mesh.material = mat;
          }
        }
      });
    }, [scene, isSelected, hasViolation]);

    return <primitive object={scene} />;
  } catch (err) {
    onError();
    return null;
  }
}

function FallbackBox({
  item,
  isSelected,
  hasViolation,
}: {
  item: FurnitureItem;
  isSelected: boolean;
  hasViolation: boolean;
}) {
  const color = hasViolation
    ? '#ef4444'
    : isSelected
    ? '#3b82f6'
    : '#64748b';

  return (
    <mesh
      position={[0, item.height / 2, 0]}
      castShadow
      receiveShadow
    >
      <boxGeometry args={[item.width, item.height, item.depth]} />
      <meshStandardMaterial
        color={color}
        roughness={0.4}
        metalness={0.1}
      />
    </mesh>
  );
}

// ── Viewport Scene Controller & Helper Management ──────────────────────────

interface SceneControllerProps {
  onCaptureReady: (gl: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.Camera) => void;
  showCeiling: boolean;
  presetTrigger: { preset: 'dollhouse' | 'interior'; seq: number };
}

function SceneController({ onCaptureReady, showCeiling, presetTrigger }: SceneControllerProps) {
  const { gl, scene, camera } = useThree();
  const selectedItemId = useStudioStore((s) => s.selectedItemId);
  const selectItem = useStudioStore((s) => s.selectItem);
  const transformMode = useStudioStore((s) => s.transformMode);
  const sceneGraph = useStudioStore((s) => s.sceneGraph);
  const project = useStudioStore((s) => s.project);
  const violations = useStudioStore((s) => s.violations);
  const optimisticUpdateItem = useStudioStore((s) => s.optimisticUpdateItem);
  const commitItemTransform = useStudioStore((s) => s.commitItemTransform);

  const [isDragging, setIsDragging] = useState(false);
  const transformRef = useRef<any>(null);
  const controlsRef = useRef<any>(null);
  const lastCenteredProjectId = useRef<string | null>(null);

  // Publish renderer/scene handles for offscreen render captures
  useEffect(() => {
    onCaptureReady(gl, scene, camera);
  }, [gl, scene, camera, onCaptureReady]);

  // Requirement 1: Auto-center OrbitControls target to [cx, 1.2, cz] automatically when project loads
  useEffect(() => {
    if (
      project?.project_id &&
      project.project_id !== lastCenteredProjectId.current &&
      sceneGraph?.room?.floor_polygon_xz &&
      sceneGraph.room.floor_polygon_xz.length > 0
    ) {
      lastCenteredProjectId.current = project.project_id;
      const bounds = getRoomBounds(sceneGraph.room.floor_polygon_xz);
      const ceilingH = sceneGraph.room.ceiling_height || 2.8;
      const spanZ = bounds.maxZ - bounds.minZ;
      const camY = Math.max(ceilingH * 2.2, 5.0);
      const camZ = bounds.maxZ + Math.max(spanZ * 0.6, 2.5);

      // Auto-center camera & target
      camera.position.set(bounds.cx, camY, camZ);
      if (controlsRef.current) {
        controlsRef.current.target.set(bounds.cx, 1.2, bounds.cz);
        controlsRef.current.update();
      }
      camera.lookAt(bounds.cx, 1.2, bounds.cz);
    }
  }, [project?.project_id, sceneGraph?.room, camera]);

  // Requirement 1: Camera Preset changes (Dollhouse vs Interior Render View)
  useEffect(() => {
    if (presetTrigger.seq === 0) return;
    const bounds = getRoomBounds(sceneGraph?.room?.floor_polygon_xz);
    const ceilingH = sceneGraph?.room?.ceiling_height || 2.8;

    if (presetTrigger.preset === 'dollhouse') {
      // Dollhouse View: Positions camera above/outside looking down at [cx, 0, cz]
      const spanZ = bounds.maxZ - bounds.minZ;
      const camY = Math.max(ceilingH * 2.2, 5.0);
      const camZ = bounds.maxZ + Math.max(spanZ * 0.6, 2.5);
      camera.position.set(bounds.cx, camY, camZ);
      if (controlsRef.current) {
        controlsRef.current.target.set(bounds.cx, 0, bounds.cz);
        controlsRef.current.update();
      }
      camera.lookAt(bounds.cx, 0, bounds.cz);
    } else {
      // Interior Render View (Eye-Level): Moves camera inside at [minX + 0.4, 1.55, minZ + 0.4] looking toward [cx, 1.2, cz]
      camera.position.set(bounds.minX + 0.4, 1.55, bounds.minZ + 0.4);
      if (controlsRef.current) {
        controlsRef.current.target.set(bounds.cx, 1.2, bounds.cz);
        controlsRef.current.update();
      }
      camera.lookAt(bounds.cx, 1.2, bounds.cz);
    }
  }, [presetTrigger, camera, sceneGraph?.room]);

  // Find currently selected furniture item
  const selectedItem = sceneGraph?.furniture.find((f) => f.id === selectedItemId);

  // Attach Three.js dragging-changed event listener to TransformControls
  useEffect(() => {
    const controls = transformRef.current;
    if (!controls) return;

    const onDraggingChanged = (e: any) => {
      const dragging = Boolean(e?.value);
      setIsDragging(dragging);

      if (!dragging && selectedItem) {
        const obj = controls.object;
        if (obj) {
          const newX = parseFloat(obj.position.x.toFixed(3));
          const newZ = parseFloat(obj.position.z.toFixed(3));

          let newYaw = THREE.MathUtils.radToDeg(-obj.rotation.y);
          newYaw = ((newYaw % 360) + 360) % 360; // Normalize 0..360
          newYaw = parseFloat(newYaw.toFixed(1));

          commitItemTransform(selectedItem.id, {
            x: newX,
            y: 0.0, // Strictly locked to floor
            z: newZ,
            yaw_deg: newYaw,
          });
        }
      }
    };

    controls.addEventListener('dragging-changed', onDraggingChanged);
    return () => controls.removeEventListener('dragging-changed', onDraggingChanged);
  }, [selectedItem, commitItemTransform]);

  const handleTransform = () => {
    if (selectedItem && transformRef.current?.object) {
      const obj = transformRef.current.object;
      optimisticUpdateItem(selectedItem.id, {
        x: obj.position.x,
        y: 0.0,
        z: obj.position.z,
      });
    }
  };

  return (
    <>
      <OrbitControls
        ref={controlsRef}
        enabled={!isDragging}
        makeDefault
        minDistance={0.2}
        maxDistance={25}
        maxPolarAngle={showCeiling ? Math.PI - 0.02 : Math.PI / 2 - 0.02}
      />

      {/* Lighting */}
      <ambientLight intensity={0.7} />
      <directionalLight
        position={[8, 12, 6]}
        intensity={1.2}
        castShadow
        shadow-mapSize={[2048, 2048]}
      />
      <directionalLight position={[-8, 6, -6]} intensity={0.4} />

      {/* Studio Floor Grid (Helper) */}
      <Grid
        position={[0, -0.001, 0]}
        args={[30, 30]}
        cellSize={0.5}
        cellThickness={1}
        cellColor="#2a2e39"
        sectionSize={2.0}
        sectionThickness={1.5}
        sectionColor="#3b82f6"
        fadeDistance={25}
        userData={{ isHelper: true }}
      />

      {/* 3D Room Shell (with double-sided walls and ceiling clipping) */}
      {project?.room_shell_uri && (
        <Suspense fallback={null}>
          <RoomShellMesh
            uri={project.room_shell_uri}
            showCeiling={showCeiling}
            ceilingHeight={sceneGraph?.room?.ceiling_height || 2.8}
          />
        </Suspense>
      )}

      {/* Interactive Furniture Items */}
      {sceneGraph?.furniture.map((item) => {
        const isSelected = item.id === selectedItemId;
        const hasViolation = violations.some((v) => v.item_ids.includes(item.id));

        return (
          <FurnitureMesh
            key={item.id}
            item={item}
            isSelected={isSelected}
            hasViolation={hasViolation}
            onSelect={() => selectItem(item.id)}
          />
        );
      })}

      {/* TransformControls for Selected Item */}
      {selectedItem && (
        <TransformControls
          ref={transformRef}
          position={[selectedItem.x, selectedItem.y, selectedItem.z]}
          rotation={[0, THREE.MathUtils.degToRad(-selectedItem.yaw_deg), 0]}
          mode={transformMode}
          // Strict Constraint 1: Disable Y-axis translation (furniture rests flush on floor)
          showY={transformMode === 'rotate'}
          // Strict Constraint 2: Disable X/Z rotation (only yaw rotation around vertical +Y axis)
          showX={transformMode === 'translate'}
          showZ={transformMode === 'translate'}
          size={0.75}
          onObjectChange={handleTransform}
          userData={{ isHelper: true }}
        />
      )}
    </>
  );
}

// ── Main Viewport Component ────────────────────────────────────────────────

interface Viewport3DProps {
  onCaptureReady: (gl: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.Camera) => void;
}

export function Viewport3D({ onCaptureReady }: Viewport3DProps) {
  const selectedItemId = useStudioStore((s) => s.selectedItemId);
  const selectItem = useStudioStore((s) => s.selectItem);
  const violations = useStudioStore((s) => s.violations);
  const revertItem = useStudioStore((s) => s.revertItem);
  const transformMode = useStudioStore((s) => s.transformMode);
  const setTransformMode = useStudioStore((s) => s.setTransformMode);

  // Camera Presets State: Dollhouse (ceiling hidden) vs Interior Render View (ceiling shown)
  const [cameraPreset, setCameraPreset] = useState<'dollhouse' | 'interior'>('dollhouse');
  const [showCeiling, setShowCeiling] = useState(false);
  const [presetTrigger, setPresetTrigger] = useState<{
    preset: 'dollhouse' | 'interior';
    seq: number;
  }>({
    preset: 'dollhouse',
    seq: 0,
  });

  const handlePresetSelect = (preset: 'dollhouse' | 'interior') => {
    setCameraPreset(preset);
    setShowCeiling(preset === 'interior');
    setPresetTrigger((prev) => ({ preset, seq: prev.seq + 1 }));
  };

  return (
    <div className="relative w-full h-full bg-[#0b0d13] overflow-hidden">
      {/* 3D Canvas */}
      <Canvas
        shadows
        camera={{ position: [5, 4, 6], fov: 50 }}
        onPointerMissed={() => selectItem(null)}
        gl={{ preserveDrawingBuffer: true, antialias: true, localClippingEnabled: true }}
      >
        <SceneController
          onCaptureReady={onCaptureReady}
          showCeiling={showCeiling}
          presetTrigger={presetTrigger}
        />
      </Canvas>

      {/* Floating Mode Controls (Translate vs Rotate) - Top Left */}
      {selectedItemId && (
        <div className="absolute top-4 left-4 z-10 flex items-center space-x-1 bg-studio-panel/90 backdrop-blur border border-studio-border rounded-lg p-1 shadow-lg">
          <button
            onClick={() => setTransformMode('translate')}
            className={`flex items-center space-x-1.5 px-3 py-1.5 rounded text-xs font-medium transition ${
              transformMode === 'translate'
                ? 'bg-studio-accent text-white shadow'
                : 'text-slate-400 hover:text-white hover:bg-studio-dark'
            }`}
            title="Move on floor plane (XZ)"
          >
            <Move className="w-3.5 h-3.5" />
            <span>Move (XZ)</span>
          </button>
          <button
            onClick={() => setTransformMode('rotate')}
            className={`flex items-center space-x-1.5 px-3 py-1.5 rounded text-xs font-medium transition ${
              transformMode === 'rotate'
                ? 'bg-studio-accent text-white shadow'
                : 'text-slate-400 hover:text-white hover:bg-studio-dark'
            }`}
            title="Rotate yaw around vertical axis (Y)"
          >
            <RotateCw className="w-3.5 h-3.5" />
            <span>Rotate (Yaw)</span>
          </button>
        </div>
      )}

      {/* Requirement 1: Floating Camera Presets Toolbar - Top Right */}
      <div className="absolute top-4 right-4 z-10 flex items-center space-x-1 bg-studio-panel/90 backdrop-blur border border-studio-border rounded-lg p-1 shadow-lg">
        <button
          onClick={() => handlePresetSelect('dollhouse')}
          className={`flex items-center space-x-1.5 px-3 py-1.5 rounded text-xs font-medium transition ${
            cameraPreset === 'dollhouse'
              ? 'bg-studio-accent text-white shadow'
              : 'text-slate-400 hover:text-white hover:bg-studio-dark'
          }`}
          title="Dollhouse View: Camera above looking down, ceiling hidden for easy furniture editing"
        >
          <Box className="w-3.5 h-3.5" />
          <span>Dollhouse View</span>
        </button>
        <button
          onClick={() => handlePresetSelect('interior')}
          className={`flex items-center space-x-1.5 px-3 py-1.5 rounded text-xs font-medium transition ${
            cameraPreset === 'interior'
              ? 'bg-studio-accent text-white shadow'
              : 'text-slate-400 hover:text-white hover:bg-studio-dark'
          }`}
          title="Interior Render View: Eye-level perspective inside room, ceiling shown for 4K renders"
        >
          <Eye className="w-3.5 h-3.5" />
          <span>Interior Render View</span>
        </button>
      </div>

      {/* Violation Alert Banner with One-Click Revert */}
      {violations.length > 0 && (
        <div className="absolute bottom-6 left-1/2 -translate-x-1/2 z-20 max-w-xl w-full px-4">
          <div className="bg-red-950/95 border border-red-500/50 backdrop-blur rounded-xl p-4 shadow-2xl flex items-start justify-between space-x-4">
            <div className="flex items-start space-x-3">
              <AlertCircle className="w-5 h-5 text-red-400 shrink-0 mt-0.5" />
              <div>
                <h4 className="text-sm font-semibold text-red-200">
                  Geometry Rule Violations ({violations.length})
                </h4>
                <ul className="mt-1 space-y-1">
                  {violations.map((v, i) => (
                    <li key={i} className="text-xs text-red-300/90 leading-relaxed">
                      <span className="font-mono font-semibold uppercase text-red-400 mr-1.5">
                        [{v.rule}]
                      </span>
                      {v.message}
                    </li>
                  ))}
                </ul>
              </div>
            </div>

            {selectedItemId && (
              <button
                onClick={() => revertItem(selectedItemId)}
                className="shrink-0 flex items-center space-x-1.5 px-3 py-1.5 bg-red-800 hover:bg-red-700 text-white rounded-lg text-xs font-semibold shadow transition"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Revert Move</span>
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
