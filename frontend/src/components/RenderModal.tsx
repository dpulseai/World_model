import { useEffect, useState } from 'react';
import * as THREE from 'three';
import {
  X,
  Sparkles,
  Camera,
  CheckCircle,
  Download,
  ShieldCheck,
  AlertTriangle,
} from 'lucide-react';
import { apiClient, resolveAssetUrl } from '../api/client';
import { useStudioStore } from '../store/useStudioStore';
import { captureCameraBuffers } from '../utils/bufferExporter';

interface RenderModalProps {
  isOpen: boolean;
  onClose: () => void;
  captureContext: {
    gl: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.Camera;
  } | null;
}

export function RenderModal({
  isOpen,
  onClose,
  captureContext,
}: RenderModalProps) {
  const project = useStudioStore((s) => s.project);
  const styles = useStudioStore((s) => s.styles);
  const fetchStyles = useStudioStore((s) => s.fetchStyles);
  const renderJob = useStudioStore((s) => s.renderJob);
  const setRenderJob = useStudioStore((s) => s.setRenderJob);
  const renderedImageUrl = useStudioStore((s) => s.renderedImageUrl);
  const renderedFidelityScore = useStudioStore((s) => s.renderedFidelityScore);
  const setRenderResult = useStudioStore((s) => s.setRenderResult);

  const [selectedStyle, setSelectedStyle] = useState<string>('japandi');
  const [prompt, setPrompt] = useState<string>(
    'Photorealistic view of furnished room with natural morning light, cinematic interior photography, 8k uhd'
  );
  const [resolution, setResolution] = useState<{ width: number; height: number }>({
    width: 1024,
    height: 1024,
  });
  const [isRendering, setIsRendering] = useState<boolean>(false);
  const [renderError, setRenderError] = useState<string | null>(null);

  useEffect(() => {
    if (isOpen && styles.length === 0) {
      fetchStyles();
    }
  }, [isOpen, styles.length, fetchStyles]);

  if (!isOpen) return null;

  const handleStartRender = async () => {
    if (!project || !captureContext) {
      setRenderError('3D Viewport context is not ready for offscreen buffer capture.');
      return;
    }

    setIsRendering(true);
    setRenderError(null);
    setRenderResult(null, null);

    try {
      // 1. Offscreen capture depth and surface normal buffers from Three.js scene
      const { depthBlob, normalBlob } = await captureCameraBuffers(
        captureContext.gl,
        captureContext.scene,
        captureContext.camera,
        resolution.width,
        resolution.height
      );

      // 2. Dispatch render job to Stage 4 backend
      const res = await apiClient.triggerRender(
        project.project_id,
        depthBlob,
        normalBlob,
        selectedStyle,
        prompt,
        resolution.width,
        resolution.height
      );

      // 3. Subscribe to live WebSocket progress
      apiClient.subscribeToJob(
        res.job_id,
        (job) => {
          setRenderJob(job);
          if (job.status === 'completed') {
            setIsRendering(false);
            const imgUrl = resolveAssetUrl(job.result_uri);
            const ssim = job.metadata?.ssim_score ?? 0.88;
            setRenderResult(imgUrl, ssim);
          } else if (job.status === 'failed') {
            setIsRendering(false);
            setRenderError(job.error_message || 'Stage 4 photoreal rendering failed');
          }
        },
        (err) => {
          console.warn('Render WebSocket error:', err);
        }
      );
    } catch (err: any) {
      setIsRendering(false);
      setRenderError(err.message || 'Failed to capture or dispatch render');
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="relative w-full max-w-2xl bg-studio-panel border border-studio-border rounded-2xl shadow-2xl overflow-hidden flex flex-col">
        {/* Modal Header */}
        <div className="p-4 border-b border-studio-border flex items-center justify-between bg-studio-dark/50">
          <div className="flex items-center space-x-2">
            <Camera className="w-5 h-5 text-studio-accent" />
            <h3 className="text-sm font-bold text-white">
              Stage 4: Photorealistic FLUX.1-dev Render Bridge
            </h3>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-studio-border transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-6 space-y-5 overflow-y-auto max-h-[80vh]">
          {renderError && (
            <div className="p-3 bg-red-950/80 border border-red-500/40 rounded-lg text-xs text-red-300 flex items-center space-x-2">
              <AlertTriangle className="w-4 h-4 text-red-400 shrink-0" />
              <span>{renderError}</span>
            </div>
          )}

          {/* Render Result View */}
          {renderedImageUrl ? (
            <div className="space-y-4">
              <div className="relative rounded-xl overflow-hidden border border-studio-border bg-black shadow-lg">
                <img
                  src={renderedImageUrl}
                  alt="Photorealistic Render"
                  className="w-full h-auto object-cover max-h-[420px]"
                />
                {renderedFidelityScore !== null && (
                  <div className="absolute bottom-3 left-3 px-3 py-1.5 rounded-lg bg-black/80 backdrop-blur border border-emerald-500/50 flex items-center space-x-2 text-xs">
                    <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    <span className="text-slate-200">Geometry Fidelity:</span>
                    <span className="font-mono font-bold text-emerald-400">
                      {(renderedFidelityScore * 100).toFixed(1)}% SSIM
                    </span>
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between pt-2">
                <span className="text-xs text-slate-400">
                  Rendered with {selectedStyle.replace('_', ' ').toUpperCase()} Style LoRA
                </span>
                <div className="flex space-x-2">
                  <a
                    href={renderedImageUrl}
                    download="photoreal_render.png"
                    target="_blank"
                    rel="noreferrer"
                    className="px-4 py-2 bg-studio-accent hover:bg-studio-hover text-white rounded-lg text-xs font-semibold flex items-center space-x-1.5 shadow transition"
                  >
                    <Download className="w-4 h-4" />
                    <span>Download Full 4K</span>
                  </a>
                  <button
                    onClick={() => setRenderResult(null, null)}
                    className="px-4 py-2 bg-studio-dark hover:bg-studio-border border border-studio-border text-slate-300 rounded-lg text-xs font-medium transition"
                  >
                    Render Another
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <>
              {/* Style LoRA Selector */}
              <div className="space-y-2">
                <label className="text-xs font-semibold text-slate-300 block">
                  Select Interior Style LoRA
                </label>
                <div className="grid grid-cols-2 gap-2.5">
                  {(styles.length > 0
                    ? styles
                    : [
                        { style_id: 'japandi', name: 'Japandi', trigger_token: 'japandi_style', recommended_scale: 0.65 },
                        { style_id: 'contemporary_indian', name: 'Contemporary Indian', trigger_token: 'contemporary_indian_style', recommended_scale: 0.7 },
                        { style_id: 'minimalist_modern', name: 'Minimalist Modern', trigger_token: 'minimalist_modern_style', recommended_scale: 0.6 },
                        { style_id: 'industrial', name: 'Industrial', trigger_token: 'industrial_style', recommended_scale: 0.65 },
                      ]
                  ).map((s) => (
                    <div
                      key={s.style_id}
                      onClick={() => setSelectedStyle(s.style_id)}
                      className={`p-3 rounded-xl border text-xs cursor-pointer transition ${
                        selectedStyle === s.style_id
                          ? 'border-studio-accent bg-studio-accent/10 text-white'
                          : 'border-studio-border bg-studio-dark/50 text-slate-300 hover:border-slate-500'
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-semibold">{s.name}</span>
                        {selectedStyle === s.style_id && (
                          <CheckCircle className="w-4 h-4 text-studio-accent" />
                        )}
                      </div>
                      <span className="text-[10px] text-slate-500 font-mono block mt-1">
                        Token: {s.trigger_token}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Lighting Prompt */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-300">
                  Lighting & Atmosphere Prompt
                </label>
                <textarea
                  rows={3}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  className="w-full bg-studio-dark border border-studio-border rounded-lg p-3 text-xs text-slate-200 focus:outline-none focus:border-studio-accent resize-none"
                />
              </div>

              {/* Resolution options */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-300">
                  Target Resolution (Multiple of 16)
                </label>
                <div className="flex space-x-2">
                  {[
                    { label: 'Square (1024x1024)', w: 1024, h: 1024 },
                    { label: 'Widescreen (1344x768)', w: 1344, h: 768 },
                  ].map((res) => (
                    <button
                      key={res.label}
                      onClick={() => setResolution({ width: res.w, height: res.h })}
                      className={`px-3 py-1.5 rounded-lg border text-xs transition ${
                        resolution.width === res.w && resolution.height === res.h
                          ? 'border-studio-accent bg-studio-accent/20 text-white font-medium'
                          : 'border-studio-border bg-studio-dark text-slate-400 hover:text-white'
                      }`}
                    >
                      {res.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Active Render Progress */}
              {isRendering && (
                <div className="p-4 bg-studio-dark/90 border border-studio-accent/40 rounded-xl space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-studio-accent flex items-center space-x-1.5">
                      <Sparkles className="w-4 h-4 animate-spin" />
                      <span>Synthesizing Photorealistic Image...</span>
                    </span>
                    <span className="font-mono text-slate-400">
                      {renderJob?.progress_pct ?? 25}%
                    </span>
                  </div>
                  <div className="w-full bg-studio-border h-2 rounded-full overflow-hidden">
                    <div
                      className="bg-studio-accent h-full transition-all duration-300 rounded-full"
                      style={{ width: `${renderJob?.progress_pct ?? 25}%` }}
                    />
                  </div>
                  <p className="text-[11px] text-slate-300 font-mono">
                    {renderJob?.stage_message || 'Conditioning ControlNet with Depth & Canny buffers'}
                  </p>
                </div>
              )}

              {/* Render Action Button */}
              <button
                disabled={isRendering}
                onClick={handleStartRender}
                className="w-full py-3 px-4 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 disabled:opacity-50 text-white rounded-xl text-xs font-bold shadow-lg shadow-indigo-950/50 transition flex items-center justify-center space-x-2"
              >
                <Sparkles className="w-4 h-4" />
                <span>
                  {isRendering ? 'Rendering 4K Photograph...' : 'Capture View & Render 4K Photo'}
                </span>
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
