import { useState } from 'react';
import {
  Upload,
  Sparkles,
  Layers,
  Ruler,
  Compass,
  AlertTriangle,
  Camera,
  Play,
  RotateCcw,
} from 'lucide-react';
import { useStudioStore } from '../store/useStudioStore';

interface SidebarProps {
  onOpenRenderModal: () => void;
}

export function Sidebar({ onOpenRenderModal }: SidebarProps) {
  const project = useStudioStore((s) => s.project);
  const sceneGraph = useStudioStore((s) => s.sceneGraph);
  const selectedItemId = useStudioStore((s) => s.selectedItemId);
  const selectItem = useStudioStore((s) => s.selectItem);
  const activeJob = useStudioStore((s) => s.activeJob);
  const violations = useStudioStore((s) => s.violations);
  const revertItem = useStudioStore((s) => s.revertItem);
  const isLoading = useStudioStore((s) => s.isLoading);
  const errorMessage = useStudioStore((s) => s.errorMessage);
  const createAndTrackProject = useStudioStore((s) => s.createAndTrackProject);

  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [ceilingHeight, setCeilingHeight] = useState<number>(2.8);
  const [stylePrompt, setStylePrompt] = useState<string>(
    'Modern warm minimalist interior with oak finishes and neutral palette'
  );

  const selectedItem = sceneGraph?.furniture.find((f) => f.id === selectedItemId);

  const handleCreateProject = async (useDemo: boolean = false) => {
    try {
      await createAndTrackProject(
        useDemo ? null : videoFile,
        ceilingHeight,
        stylePrompt
      );
    } catch (err) {
      console.error(err);
    }
  };

  return (
    <aside className="w-96 h-full bg-studio-panel border-r border-studio-border flex flex-col shrink-0 overflow-y-auto">
      {/* App Header */}
      <div className="p-4 border-b border-studio-border flex items-center justify-between">
        <div className="flex items-center space-x-2.5">
          <div className="w-8 h-8 rounded-lg bg-studio-accent/20 border border-studio-accent/50 flex items-center justify-center text-studio-accent">
            <Layers className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-sm font-bold text-white tracking-wide">
              Interior Studio 3D
            </h1>
            <p className="text-[11px] text-slate-400">Neuro-Symbolic B2B SaaS</p>
          </div>
        </div>
        <span className="text-[10px] uppercase font-mono px-2 py-0.5 rounded bg-emerald-950/80 border border-emerald-500/30 text-emerald-400 font-semibold">
          v0.1.0
        </span>
      </div>

      <div className="p-4 space-y-6 flex-1">
        {/* Error Banner */}
        {errorMessage && (
          <div className="p-3 bg-red-950/80 border border-red-500/40 rounded-lg text-xs text-red-300 flex items-start space-x-2">
            <AlertTriangle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
            <span>{errorMessage}</span>
          </div>
        )}

        {/* Live Pipeline Progress (Stages 1 -> 2 -> 3) */}
        {activeJob && activeJob.status === 'running' && (
          <div className="p-4 bg-studio-dark/80 border border-studio-accent/40 rounded-xl space-y-3 shadow-inner">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-studio-accent flex items-center space-x-1.5">
                <Sparkles className="w-3.5 h-3.5 animate-spin" />
                <span>Generating 3D Interior</span>
              </span>
              <span className="font-mono text-slate-400">
                {activeJob.progress_pct}%
              </span>
            </div>
            <div className="w-full bg-studio-border h-2 rounded-full overflow-hidden">
              <div
                className="bg-studio-accent h-full transition-all duration-300 rounded-full"
                style={{ width: `${activeJob.progress_pct}%` }}
              />
            </div>
            <p className="text-[11px] text-slate-300 font-mono truncate">
              {activeJob.stage_message}
            </p>
          </div>
        )}

        {/* Project Setup / Upload Section */}
        {!project && (
          <div className="space-y-4">
            <h2 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
              1. New Room Reconstruction
            </h2>

            {/* Video Dropzone */}
            <label className="border-2 border-dashed border-studio-border hover:border-studio-accent/60 rounded-xl p-5 flex flex-col items-center justify-center cursor-pointer transition bg-studio-dark/40 group">
              <Upload className="w-6 h-6 text-slate-400 group-hover:text-studio-accent mb-2 transition" />
              <span className="text-xs font-medium text-slate-300 text-center">
                {videoFile ? videoFile.name : 'Upload Walkthrough Video'}
              </span>
              <span className="text-[10px] text-slate-500 mt-0.5">
                .mp4 or .mov (30-60 sec)
              </span>
              <input
                type="file"
                accept="video/mp4,video/quicktime"
                className="hidden"
                onChange={(e) => setVideoFile(e.target.files?.[0] || null)}
              />
            </label>

            {/* Metric Ceiling Height Lock */}
            <div className="space-y-1.5">
              <label className="text-xs text-slate-300 flex items-center justify-between">
                <span>Ceiling Height (Scale Lock)</span>
                <span className="font-mono text-studio-accent">
                  {ceilingHeight.toFixed(2)} m
                </span>
              </label>
              <input
                type="range"
                min="2.2"
                max="4.0"
                step="0.05"
                value={ceilingHeight}
                onChange={(e) => setCeilingHeight(parseFloat(e.target.value))}
                className="w-full accent-studio-accent cursor-pointer"
              />
            </div>

            {/* Style Prompt */}
            <div className="space-y-1.5">
              <label className="text-xs text-slate-300">Interior Style Prompt</label>
              <textarea
                rows={2}
                value={stylePrompt}
                onChange={(e) => setStylePrompt(e.target.value)}
                className="w-full bg-studio-dark border border-studio-border rounded-lg p-2.5 text-xs text-slate-200 focus:outline-none focus:border-studio-accent resize-none"
              />
            </div>

            {/* Action Buttons */}
            <div className="space-y-2 pt-2">
              <button
                disabled={Boolean(isLoading || (activeJob && activeJob.status === 'running'))}
                onClick={() => handleCreateProject(false)}
                className="w-full py-2.5 px-4 bg-studio-accent hover:bg-studio-hover disabled:opacity-50 text-white rounded-lg text-xs font-semibold shadow transition flex items-center justify-center space-x-2"
              >
                <Sparkles className="w-4 h-4" />
                <span>Reconstruct & Plan Layout</span>
              </button>

              <button
                disabled={Boolean(isLoading || (activeJob && activeJob.status === 'running'))}
                onClick={() => handleCreateProject(true)}
                className="w-full py-2 px-4 bg-studio-dark hover:bg-studio-border border border-studio-border text-slate-300 rounded-lg text-xs font-medium transition flex items-center justify-center space-x-2"
              >
                <Play className="w-3.5 h-3.5 text-emerald-400" />
                <span>Use Demo Room (Instant Mock)</span>
              </button>
            </div>
          </div>
        )}

        {/* Selected Furniture Inspector */}
        {selectedItem && (
          <div className="space-y-3.5 p-4 bg-studio-dark/60 border border-studio-border rounded-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold text-white capitalize flex items-center space-x-1.5">
                <span className="w-2 h-2 rounded-full bg-studio-accent" />
                <span>{selectedItem.category.replace('_', ' ')}</span>
              </h3>
              <span className="text-[10px] font-mono text-slate-400">
                ID: {selectedItem.id.slice(0, 8)}
              </span>
            </div>

            {/* Dimensions */}
            <div className="grid grid-cols-3 gap-2 text-center">
              <div className="bg-studio-panel/80 p-2 rounded-lg border border-studio-border/60">
                <span className="text-[10px] text-slate-400 block">Width</span>
                <span className="text-xs font-mono font-semibold text-slate-200">
                  {selectedItem.width.toFixed(2)}m
                </span>
              </div>
              <div className="bg-studio-panel/80 p-2 rounded-lg border border-studio-border/60">
                <span className="text-[10px] text-slate-400 block">Depth</span>
                <span className="text-xs font-mono font-semibold text-slate-200">
                  {selectedItem.depth.toFixed(2)}m
                </span>
              </div>
              <div className="bg-studio-panel/80 p-2 rounded-lg border border-studio-border/60">
                <span className="text-[10px] text-slate-400 block">Height</span>
                <span className="text-xs font-mono font-semibold text-slate-200">
                  {selectedItem.height.toFixed(2)}m
                </span>
              </div>
            </div>

            {/* Position and Yaw */}
            <div className="space-y-1.5 text-xs text-slate-300">
              <div className="flex justify-between items-center text-[11px]">
                <span className="text-slate-400 flex items-center space-x-1">
                  <Ruler className="w-3 h-3" />
                  <span>Floor Position (X, Z)</span>
                </span>
                <span className="font-mono text-slate-200">
                  ({selectedItem.x.toFixed(2)}, {selectedItem.z.toFixed(2)}) m
                </span>
              </div>
              <div className="flex justify-between items-center text-[11px]">
                <span className="text-slate-400 flex items-center space-x-1">
                  <Compass className="w-3 h-3" />
                  <span>Rotation (Yaw)</span>
                </span>
                <span className="font-mono text-slate-200">
                  {selectedItem.yaw_deg.toFixed(1)}°
                </span>
              </div>
            </div>

            {/* Revert Button if item violates geometric checks */}
            {violations.some((v) => v.item_ids.includes(selectedItem.id)) && (
              <button
                onClick={() => revertItem(selectedItem.id)}
                className="w-full mt-2 py-1.5 px-3 bg-red-900/80 hover:bg-red-800 text-red-200 border border-red-500/50 rounded-lg text-xs font-medium flex items-center justify-center space-x-1.5 transition"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Revert to Valid Position</span>
              </button>
            )}
          </div>
        )}

        {/* Room Furniture Catalog List */}
        {sceneGraph && sceneGraph.furniture.length > 0 && (
          <div className="space-y-2">
            <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
              Placed Furniture ({sceneGraph.furniture.length})
            </h3>
            <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
              {sceneGraph.furniture.map((item) => {
                const isSelected = item.id === selectedItemId;
                const hasViolation = violations.some((v) =>
                  v.item_ids.includes(item.id)
                );

                return (
                  <div
                    key={item.id}
                    onClick={() => selectItem(item.id)}
                    className={`p-2.5 rounded-lg border text-xs cursor-pointer flex items-center justify-between transition ${
                      hasViolation
                        ? 'border-red-500/60 bg-red-950/40 text-red-200'
                        : isSelected
                        ? 'border-studio-accent bg-studio-accent/10 text-white font-medium'
                        : 'border-studio-border/60 hover:border-slate-500 bg-studio-dark/40 text-slate-300'
                    }`}
                  >
                    <span className="capitalize">
                      {item.category.replace('_', ' ')}
                    </span>
                    <span className="font-mono text-[10px] text-slate-400">
                      {item.width.toFixed(1)}x{item.depth.toFixed(1)}m
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Stage 4 Photorealistic Render Trigger */}
        {project && (
          <div className="pt-4 border-t border-studio-border">
            <button
              onClick={onOpenRenderModal}
              className="w-full py-3 px-4 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white rounded-xl text-xs font-bold shadow-lg shadow-indigo-950/50 transition flex items-center justify-center space-x-2"
            >
              <Camera className="w-4 h-4" />
              <span>Render 4K Photoreal Image</span>
            </button>
            <p className="text-[10px] text-slate-400 text-center mt-2">
              Exports Depth & Normal maps to FLUX.1-dev with SSIM QA verification
            </p>
          </div>
        )}
      </div>
    </aside>
  );
}
