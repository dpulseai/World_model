import React, { useState } from 'react';
import { Search, Plus, RefreshCw, Layers } from 'lucide-react';
import { useAtlasStore } from '../../store/useAtlasStore';
import type { AtlasToolId } from '../../types/atlas';
import { ToolIcon } from './AtlasSidebar';

interface AtlasLibraryViewProps {
  onOpenSession: (sessionId: string) => void;
  onNewWorld: () => void;
  onRefresh: () => Promise<void>;
}

export const AtlasLibraryView: React.FC<AtlasLibraryViewProps> = ({
  onOpenSession,
  onNewWorld,
  onRefresh,
}) => {
  const { sessions, isLoadingSessions } = useAtlasStore();
  const [query, setQuery] = useState('');
  const [modeFilter, setModeFilter] = useState<string>('all');

  const filtered = sessions.filter((s) => {
    const matchesText =
      s.title.toLowerCase().includes(query.toLowerCase()) ||
      s.style_label.toLowerCase().includes(query.toLowerCase());
    const matchesMode = modeFilter === 'all' || s.mode === modeFilter;
    return matchesText && matchesMode;
  });

  const getTool = (mode: string): AtlasToolId => {
    if (mode === 'plan_2d_prompt' || mode === 'text_only') return 'chisel';
    if (mode === 'image_prompt' || mode === 'panorama_prompt' || mode === 'video_prompt') {
      return 'viewfinder';
    }
    return 'relight';
  };

  return (
    <div className="flex-1 overflow-y-auto px-6 py-6 lg:px-8 flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-atlas-text">Library</h1>
          <p className="text-xs text-atlas-muted mt-0.5">
            All generated 3D worlds, layouts, and Viewfinder bundles in your workspace.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => onRefresh()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-atlas-surface hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isLoadingSessions ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            onClick={onNewWorld}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-teal-600 hover:bg-teal-500 text-white"
          >
            <Plus className="w-3.5 h-3.5" />
            New World
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px] max-w-md">
          <Search className="w-4 h-4 text-atlas-muted absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search worlds or interior styles..."
            className="w-full pl-9 pr-3 py-2 rounded-xl text-xs bg-atlas-surface border border-atlas-border text-atlas-text placeholder:text-atlas-subtle outline-none focus:border-teal-500"
          />
        </div>

        <select
          value={modeFilter}
          onChange={(e) => setModeFilter(e.target.value)}
          className="px-3 py-2 rounded-xl text-xs bg-atlas-surface border border-atlas-border text-atlas-text outline-none"
        >
          <option value="all">All Modes</option>
          <option value="plan_2d_prompt">2D Plan → 3D</option>
          <option value="image_prompt">Image + Prompt</option>
          <option value="panorama_prompt">360° Panorama</option>
          <option value="video_prompt">Video + Prompt</option>
          <option value="text_only">Text → World</option>
        </select>
      </div>

      {/* Grid */}
      {filtered.length === 0 ? (
        <div className="flex-1 min-h-[240px] rounded-2xl border border-dashed border-atlas-border flex flex-col items-center justify-center gap-2 text-atlas-muted">
          <Layers className="w-6 h-6 opacity-60" />
          <span className="text-xs">No matching world sessions found.</span>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {filtered.map((s) => {
            const t = getTool(s.mode);
            return (
              <button
                key={s.session_id}
                onClick={() => onOpenSession(s.session_id)}
                className="group rounded-2xl overflow-hidden border border-atlas-border bg-atlas-surface hover:border-atlas-borderStrong text-left transition-all shadow-sm flex flex-col"
              >
                <div className="h-36 w-full bg-atlas-card overflow-hidden relative">
                  {s.thumb ? (
                    <img
                      src={s.thumb}
                      alt={s.title}
                      className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                    />
                  ) : (
                    <div className="w-full h-full atlas-dot-grid flex items-center justify-center">
                      <ToolIcon tool={t} className="w-7 h-7 opacity-80" />
                    </div>
                  )}
                  <span className="absolute top-2.5 right-2.5 px-2 py-0.5 rounded-full text-[10px] font-medium bg-black/65 text-white backdrop-blur">
                    {s.style_label}
                  </span>
                </div>
                <div className="p-3.5 flex flex-col gap-1">
                  <div className="text-[13px] font-semibold text-atlas-text truncate">
                    {s.title}
                  </div>
                  <div className="flex items-center gap-1.5 text-[11px] text-atlas-muted">
                    <ToolIcon tool={t} className="w-3 h-3" />
                    <span>{s.mode}</span>
                    <span>·</span>
                    <span>{s.num_frames} views</span>
                    {s.num_rooms ? <span>· {s.num_rooms} zones</span> : null}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};
