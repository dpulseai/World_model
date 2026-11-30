import React, { useState } from 'react';
import {
  Camera,
  Hammer,
  Sun,
  Triangle,
  Layers,
  History,
  Folder,
  ChevronDown,
  Code2,
  Sparkles,
  Plus,
} from 'lucide-react';
import { useAtlasStore } from '../../store/useAtlasStore';
import type { AtlasToolId } from '../../types/atlas';

export function ToolIcon({
  tool,
  className = 'w-4 h-4',
}: {
  tool: AtlasToolId;
  className?: string;
}) {
  switch (tool) {
    case 'viewfinder':
      return <Camera className={`${className} text-indigo-500 dark:text-indigo-400`} />;
    case 'chisel':
      return <Hammer className={`${className} text-teal-600 dark:text-teal-400`} />;
    case 'relight':
      return <Sun className={`${className} text-amber-500 dark:text-amber-400`} />;
    case 'splat_to_mesh':
      return <Triangle className={`${className} text-pink-500 dark:text-pink-400`} />;
  }
}

export const AtlasSidebar: React.FC = () => {
  const {
    workspaceMode,
    setWorkspaceMode,
    activePage,
    setActivePage,
    activeTool,
    setActiveTool,
    sidebarCollapsed,
    projectName,
    setProjectName,
    credits,
    addCredits,
  } = useAtlasStore();

  const [projectMenuOpen, setProjectMenuOpen] = useState(false);
  const projects = ['My project', '2BHK Ground Floor', 'Courtyard Villa', 'Industrial Loft'];

  if (sidebarCollapsed) {
    return null;
  }

  const handleSelectTool = (tool: AtlasToolId) => {
    setActiveTool(tool);
    if (workspaceMode === 'developer') {
      setWorkspaceMode('studio');
    }
    if (activePage !== 'home' && activePage !== 'studio') {
      setActivePage('home');
    }
  };

  return (
    <aside className="w-[244px] shrink-0 h-full bg-atlas-sidebar border-r border-atlas-border flex flex-col justify-between select-none transition-colors duration-200">
      {/* Top section */}
      <div className="p-3.5 flex flex-col gap-3.5">
        {/* Brand logo */}
        <button
          onClick={() => {
            setWorkspaceMode('studio');
            setActivePage('home');
          }}
          className="flex items-center gap-2.5 px-1.5 py-1 rounded-lg hover:bg-atlas-surfaceHover transition-colors text-left"
        >
          <svg
            viewBox="0 0 24 24"
            className="w-5 h-5 text-atlas-text shrink-0"
            fill="currentColor"
            aria-hidden="true"
          >
            <path d="M4 5.5C4 4.67 4.92 4.18 5.61 4.64L11.5 8.5V19.5L4.48 14.82C4.18 14.62 4 14.28 4 13.92V5.5Z" />
            <path
              d="M20 5.5C20 4.67 19.08 4.18 18.39 4.64L12.5 8.5V19.5L19.52 14.82C19.82 14.62 20 14.28 20 13.92V5.5Z"
              opacity="0.6"
            />
          </svg>
          <span className="font-semibold text-[15px] tracking-tight text-atlas-text">Atlas</span>
        </button>

        {/* Studio / Developer Segmented Switch */}
        <div className="grid grid-cols-2 p-1 rounded-xl bg-atlas-card border border-atlas-border">
          <button
            onClick={() => setWorkspaceMode('studio')}
            className={`flex items-center justify-center gap-1.5 py-1.5 px-2 rounded-lg text-xs font-medium transition-all ${
              workspaceMode === 'studio'
                ? 'bg-atlas-surface text-atlas-text shadow-sm border border-atlas-border'
                : 'text-atlas-muted hover:text-atlas-text'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Studio</span>
          </button>
          <button
            onClick={() => setWorkspaceMode('developer')}
            className={`flex items-center justify-center gap-1.5 py-1.5 px-2 rounded-lg text-xs font-medium transition-all ${
              workspaceMode === 'developer'
                ? 'bg-atlas-surface text-atlas-text shadow-sm border border-atlas-border'
                : 'text-atlas-muted hover:text-atlas-text'
            }`}
          >
            <Code2 className="w-3.5 h-3.5" />
            <span>Developer</span>
          </button>
        </div>

        {/* Project Switcher */}
        <div className="relative">
          <button
            onClick={() => setProjectMenuOpen((v) => !v)}
            className="w-full flex items-center justify-between px-2.5 py-2 rounded-lg hover:bg-atlas-surfaceHover text-[13px] font-medium text-atlas-text transition-colors"
          >
            <span className="flex items-center gap-2.5 truncate">
              <Folder className="w-4 h-4 text-atlas-muted shrink-0" />
              <span className="truncate">{projectName}</span>
            </span>
            <ChevronDown className="w-3.5 h-3.5 text-atlas-muted shrink-0" />
          </button>

          {projectMenuOpen && (
            <div className="absolute left-0 right-0 top-full mt-1 z-30 rounded-xl bg-atlas-surface border border-atlas-border shadow-xl p-1">
              {projects.map((p) => (
                <button
                  key={p}
                  onClick={() => {
                    setProjectName(p);
                    setProjectMenuOpen(false);
                  }}
                  className={`w-full text-left px-2.5 py-1.5 rounded-lg text-xs transition-colors ${
                    p === projectName
                      ? 'bg-atlas-surfaceHover text-atlas-text font-medium'
                      : 'text-atlas-muted hover:text-atlas-text hover:bg-atlas-surfaceHover'
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Tools Section */}
        <div className="flex flex-col gap-0.5 pt-1">
          <div className="px-2.5 pb-1.5 text-[11px] font-medium text-atlas-subtle tracking-wide">
            Tools
          </div>
          {(
            [
              { id: 'viewfinder', label: 'Viewfinder' },
              { id: 'chisel', label: 'Chisel' },
              { id: 'relight', label: 'Relight' },
              { id: 'splat_to_mesh', label: 'Splat to mesh' },
            ] as const
          ).map((item) => {
            const isActive = workspaceMode === 'studio' && activeTool === item.id;
            return (
              <button
                key={item.id}
                onClick={() => handleSelectTool(item.id)}
                className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-[13px] transition-colors ${
                  isActive
                    ? 'bg-atlas-surfaceHover text-atlas-text font-medium'
                    : 'text-atlas-muted hover:text-atlas-text hover:bg-atlas-surfaceHover/60'
                }`}
              >
                <ToolIcon tool={item.id} className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>

        {/* Workspace Section */}
        <div className="flex flex-col gap-0.5 pt-2">
          <div className="px-2.5 pb-1.5 text-[11px] font-medium text-atlas-subtle tracking-wide">
            Workspace
          </div>
          <button
            onClick={() => {
              setWorkspaceMode('studio');
              setActivePage('library');
            }}
            className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-[13px] transition-colors ${
              workspaceMode === 'studio' && activePage === 'library'
                ? 'bg-atlas-surfaceHover text-atlas-text font-medium'
                : 'text-atlas-muted hover:text-atlas-text hover:bg-atlas-surfaceHover/60'
            }`}
          >
            <Layers className="w-4 h-4 shrink-0" />
            <span>Library</span>
          </button>
          <button
            onClick={() => {
              setWorkspaceMode('studio');
              setActivePage('activity');
            }}
            className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-[13px] transition-colors ${
              workspaceMode === 'studio' && activePage === 'activity'
                ? 'bg-atlas-surfaceHover text-atlas-text font-medium'
                : 'text-atlas-muted hover:text-atlas-text hover:bg-atlas-surfaceHover/60'
            }`}
          >
            <History className="w-4 h-4 shrink-0" />
            <span>Activity</span>
          </button>
        </div>
      </div>

      {/* Bottom Credits & Profile */}
      <div className="p-3.5 border-t border-atlas-border flex flex-col gap-3">
        <div className="flex items-center justify-between px-1">
          <span className="text-xs text-atlas-muted">
            <strong className="text-atlas-text font-semibold">{credits.toLocaleString()}</strong>{' '}
            Studio credits
          </span>
          <button
            onClick={() => addCredits(500)}
            title="Top up 500 demo Studio credits"
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium bg-atlas-card hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text transition-colors"
          >
            <Plus className="w-3 h-3" />
            Add
          </button>
        </div>

        <div className="flex items-center justify-between px-1.5 py-1.5 rounded-xl hover:bg-atlas-surfaceHover transition-colors cursor-pointer">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-full bg-gradient-to-br from-emerald-500 to-teal-700 flex items-center justify-center text-[11px] font-bold text-white shrink-0 shadow-sm">
              VJ
            </div>
            <div className="min-w-0">
              <div className="text-[13px] font-medium text-atlas-text truncate">Vedant Jadhav</div>
              <div className="text-[11px] text-atlas-muted truncate">Personal workspace</div>
            </div>
          </div>
          <ChevronDown className="w-3.5 h-3.5 text-atlas-muted shrink-0" />
        </div>
      </div>
    </aside>
  );
};
