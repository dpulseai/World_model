import React from 'react';
import {
  ArrowRight,
  Globe,
  Sparkles,
  Plus,
  Box,
  Sun,
  Layers,
  Image as ImageIcon,
} from 'lucide-react';
import { ATLAS_TOOLS } from '../../data/atlasTools';
import { useAtlasStore } from '../../store/useAtlasStore';
import type { AtlasToolId, WorldSessionMeta } from '../../types/atlas';
import { IsometricRoomPreview } from './IsometricRoomPreview';
import { ToolIcon } from './AtlasSidebar';

interface AtlasHomeViewProps {
  onOpenTool: (tool: AtlasToolId, presetMode?: string) => void;
  onOpenSession: (sessionId: string) => void;
}

function getSessionTool(mode: string): AtlasToolId {
  if (mode === 'plan_2d_prompt' || mode === 'text_only') return 'chisel';
  if (mode === 'image_prompt' || mode === 'panorama_prompt' || mode === 'video_prompt') {
    return 'viewfinder';
  }
  return 'relight';
}

function getSessionToolLabel(mode: string): string {
  const t = getSessionTool(mode);
  return ATLAS_TOOLS[t].name;
}

export const AtlasHomeView: React.FC<AtlasHomeViewProps> = ({
  onOpenTool,
  onOpenSession,
}) => {
  const { activeTool, setActiveTool, sessions, isLoadingSessions } = useAtlasStore();
  const tool = ATLAS_TOOLS[activeTool];

  const viewfinder = ATLAS_TOOLS.viewfinder;
  const chisel = ATLAS_TOOLS.chisel;
  const relight = ATLAS_TOOLS.relight;
  const splatToMesh = ATLAS_TOOLS.splat_to_mesh;

  const displayedSessions: WorldSessionMeta[] = sessions.slice(0, 4);

  return (
    <div className="flex-1 overflow-y-auto px-6 py-5 lg:px-8 lg:py-6 flex flex-col justify-between gap-6">
      {/* Top Hero Showcase Row (Matches World Labs Atlas Hero) */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-center min-h-[340px]">
        {/* Left: Tool Title + 3-Step Pipeline Spec + CTA */}
        <div className="xl:col-span-4 flex flex-col justify-center gap-4">
          <div>
            <h1 className="text-[32px] leading-tight font-semibold tracking-tight text-atlas-text">
              {tool.name}
            </h1>
            <p className="text-sm text-atlas-muted mt-1">{tool.subtitle}</p>
          </div>

          <div className="flex flex-col gap-3.5 text-[13px] pt-1">
            {/* Step 1: Input */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center gap-1.5 font-medium text-atlas-text">
                <span>1 · Input</span>
                <ImageIcon className="w-3.5 h-3.5 text-atlas-muted" />
                <Box className="w-3.5 h-3.5 text-atlas-muted" />
              </div>
              <p className="text-atlas-muted text-xs">{tool.step1Desc}</p>
              <div className="flex flex-wrap gap-1.5 pt-0.5">
                {tool.inputFormats.map((fmt) => (
                  <span
                    key={fmt}
                    className="px-2 py-0.5 rounded-md text-[11px] font-mono font-medium bg-atlas-card border border-atlas-border text-atlas-text/90"
                  >
                    {fmt}
                  </span>
                ))}
              </div>
            </div>

            {/* Step 2: What it does */}
            <div className="flex flex-col gap-1">
              <div className="flex items-center gap-1.5 font-medium text-atlas-text">
                <span>2 · What it does</span>
                <ToolIcon tool={tool.id} className="w-3.5 h-3.5" />
              </div>
              <p className="text-atlas-muted text-xs">{tool.step2Desc}</p>
            </div>

            {/* Step 3: Output */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center gap-1.5 font-medium text-atlas-text">
                <span>3 · Output</span>
                <Sparkles className="w-3.5 h-3.5 text-amber-400" />
              </div>
              <p className="text-atlas-muted text-xs">{tool.step3Desc}</p>
              <div className="flex flex-wrap gap-1.5 pt-0.5">
                {tool.outputFormats.map((fmt) => (
                  <span
                    key={fmt}
                    className="px-2 py-0.5 rounded-md text-[11px] font-mono font-medium bg-atlas-card border border-atlas-border text-atlas-text/90"
                  >
                    {fmt}
                  </span>
                ))}
              </div>
            </div>
          </div>

          <div className="pt-2">
            <button
              onClick={() => onOpenTool(tool.id)}
              className={`inline-flex items-center gap-2 px-5 py-2.5 rounded-full text-[13px] font-medium shadow-sm transition-all ${tool.ctaButtonClass}`}
            >
              <ToolIcon tool={tool.id} className="w-4 h-4 !text-current" />
              <span>{tool.ctaLabel}</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Center: Isometric 3D Interior Preview */}
        <div className="xl:col-span-6 flex items-center justify-center min-h-[280px]">
          <IsometricRoomPreview tool={activeTool} />
        </div>

        {/* Right: Vertical Preset / Sample Cards (Room & Lantern / 2D Plan) */}
        <div className="xl:col-span-2 flex xl:flex-col gap-3 justify-end">
          <button
            onClick={() => {
              if (sessions[0]) {
                onOpenSession(sessions[0].session_id);
              } else {
                onOpenTool('chisel', 'plan_2d_prompt');
              }
            }}
            className="group relative flex-1 xl:flex-none h-[145px] rounded-2xl overflow-hidden border border-atlas-border bg-gradient-to-br from-indigo-950/90 via-slate-900 to-amber-950/70 text-left shadow-sm hover:border-atlas-borderStrong transition-all"
          >
            <div className="absolute inset-0 bg-[radial-gradient(circle_at_65%_35%,rgba(251,191,36,0.28),transparent_60%)]" />
            <div className="absolute inset-0 flex items-center justify-center opacity-80 group-hover:scale-105 transition-transform">
              <div className="w-16 h-12 rounded-lg border border-amber-300/40 bg-amber-400/10 flex items-center justify-center">
                <Layers className="w-6 h-6 text-amber-300" />
              </div>
            </div>
            <div className="absolute inset-x-0 bottom-0 p-3 bg-gradient-to-t from-black/80 via-black/40 to-transparent">
              <span className="text-xs font-semibold text-white">Room</span>
            </div>
          </button>

          <button
            onClick={() => onOpenTool('relight')}
            className="group relative flex-1 xl:flex-none h-[145px] rounded-2xl overflow-hidden border border-atlas-border bg-gradient-to-b from-zinc-900 to-black text-left shadow-sm hover:border-atlas-borderStrong transition-all"
          >
            <div className="absolute inset-0 bg-[radial-gradient(circle_at_50%_55%,rgba(245,158,11,0.35),transparent_58%)]" />
            <div className="absolute inset-0 flex items-center justify-center group-hover:scale-105 transition-transform">
              <div className="w-12 h-16 rounded-full border border-amber-400/40 bg-amber-500/10 flex items-center justify-center">
                <Sun className="w-6 h-6 text-amber-400" />
              </div>
            </div>
            <div className="absolute inset-x-0 bottom-0 p-3 bg-gradient-to-t from-black/85 via-black/40 to-transparent">
              <span className="text-xs font-semibold text-white">Lantern</span>
            </div>
          </button>
        </div>
      </section>

      {/* Middle Section: Tool Launchers Row (Atlas + Splat tools) */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Atlas group */}
        <div className="lg:col-span-6 flex flex-col gap-2.5">
          <div className="flex items-center gap-1.5 text-xs font-medium text-atlas-muted px-0.5">
            <Globe className="w-3.5 h-3.5" />
            <span>Atlas</span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {[viewfinder, chisel].map((t) => {
              const isSelected = activeTool === t.id;
              return (
                <div
                  key={t.id}
                  onClick={() => setActiveTool(t.id)}
                  onDoubleClick={() => onOpenTool(t.id)}
                  className={`group cursor-pointer rounded-2xl p-3.5 border transition-all flex items-center gap-3.5 ${
                    isSelected
                      ? `${t.accentBgClass} ${t.accentBorderClass}`
                      : 'bg-atlas-surface hover:bg-atlas-surfaceHover border-atlas-border'
                  }`}
                >
                  <div
                    className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 border ${t.accentBgClass} ${t.accentBorderClass}`}
                  >
                    <ToolIcon tool={t.id} className="w-5 h-5" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="text-[13px] font-semibold text-atlas-text truncate">
                      {t.name}
                    </div>
                    <div className="text-xs text-atlas-muted truncate">{t.shortDesc}</div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Splat tools group */}
        <div className="lg:col-span-6 flex flex-col gap-2.5">
          <div className="flex items-center gap-1.5 text-xs font-medium text-atlas-muted px-0.5">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Splat tools</span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {[relight, splatToMesh].map((t) => {
              const isSelected = activeTool === t.id;
              return (
                <div
                  key={t.id}
                  onClick={() => setActiveTool(t.id)}
                  onDoubleClick={() => onOpenTool(t.id)}
                  className={`group cursor-pointer rounded-2xl p-3.5 border transition-all flex items-center gap-3 ${
                    isSelected
                      ? `${t.accentBgClass} ${t.accentBorderClass}`
                      : 'bg-atlas-surface hover:bg-atlas-surfaceHover border-atlas-border'
                  }`}
                >
                  <div
                    className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 border ${t.accentBgClass} ${t.accentBorderClass}`}
                  >
                    <ToolIcon tool={t.id} className="w-5 h-5" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="text-[13px] font-semibold text-atlas-text truncate">
                      {t.name}
                    </div>
                    <div className="text-xs text-atlas-muted truncate">{t.shortDesc}</div>
                  </div>
                  {t.id === 'relight' && (
                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenTool('relight');
                        }}
                        title="Open Relight Studio"
                        className="w-8 h-8 rounded-full border border-atlas-border bg-atlas-surface/70 hover:bg-atlas-surface flex items-center justify-center text-atlas-text transition-colors"
                      >
                        <Layers className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenTool('relight');
                        }}
                        title="New Relight pass"
                        className="w-8 h-8 rounded-full border border-atlas-border bg-atlas-surface/70 hover:bg-atlas-surface flex items-center justify-center text-atlas-text transition-colors"
                      >
                        <Plus className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Bottom Section: Recent World Sessions */}
      <section className="flex flex-col gap-2.5">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
          {isLoadingSessions && displayedSessions.length === 0 ? (
            Array.from({ length: 4 }).map((_, i) => (
              <div
                key={i}
                className="h-[132px] rounded-2xl border border-atlas-border bg-atlas-surface animate-pulse"
              />
            ))
          ) : displayedSessions.length > 0 ? (
            displayedSessions.map((s) => {
              const sTool = getSessionTool(s.mode);
              return (
                <button
                  key={s.session_id}
                  onClick={() => onOpenSession(s.session_id)}
                  className="group relative h-[132px] rounded-2xl overflow-hidden border border-atlas-border bg-atlas-surface hover:border-atlas-borderStrong text-left transition-all shadow-sm"
                >
                  {s.thumb ? (
                    <img
                      src={s.thumb}
                      alt={s.title}
                      className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                    />
                  ) : (
                    <div className="w-full h-full atlas-dot-grid flex items-center justify-center">
                      <ToolIcon tool={sTool} className="w-6 h-6 opacity-80" />
                    </div>
                  )}
                  <div className="absolute inset-x-0 bottom-0 p-3 bg-gradient-to-t from-black/85 via-black/45 to-transparent">
                    <div className="text-[13px] font-semibold text-white truncate">
                      {s.title}
                    </div>
                    <div className="flex items-center gap-1.5 text-[11px] text-zinc-300 mt-0.5">
                      <ToolIcon tool={sTool} className="w-3 h-3 shrink-0" />
                      <span>{getSessionToolLabel(s.mode)}</span>
                      <span>·</span>
                      <span>{s.num_frames} views</span>
                      {s.num_rooms ? (
                        <>
                          <span>·</span>
                          <span>{s.num_rooms} zones</span>
                        </>
                      ) : null}
                    </div>
                  </div>
                </button>
              );
            })
          ) : (
            <button
              onClick={() => onOpenTool('chisel', 'plan_2d_prompt')}
              className="col-span-full h-[120px] rounded-2xl border border-dashed border-atlas-border hover:border-atlas-borderStrong bg-atlas-surface/50 flex flex-col items-center justify-center gap-1.5 text-atlas-muted hover:text-atlas-text transition-colors"
            >
              <Plus className="w-5 h-5" />
              <span className="text-xs font-medium">
                Create your first 3D World with Chisel or Viewfinder
              </span>
            </button>
          )}
        </div>
      </section>
    </div>
  );
};
