import React from 'react';
import {
  PanelLeft,
  Home,
  ChevronDown,
  HelpCircle,
  Sun,
  Moon,
  Cpu,
  Wifi,
  WifiOff,
} from 'lucide-react';
import { useAtlasStore } from '../../store/useAtlasStore';
import { ATLAS_TOOLS } from '../../data/atlasTools';

export const AtlasTopbar: React.FC = () => {
  const {
    theme,
    toggleTheme,
    toggleSidebar,
    activePage,
    setActivePage,
    activeTool,
    workspaceMode,
    activeSession,
    apiOnline,
    gpuOnline,
  } = useAtlasStore();

  const breadcrumbLabel =
    workspaceMode === 'developer'
      ? 'Developer API'
      : activePage === 'home'
      ? 'Home'
      : activePage === 'library'
      ? 'Library'
      : activePage === 'activity'
      ? 'Activity'
      : activeSession
      ? activeSession.metadata.title
      : ATLAS_TOOLS[activeTool].name;

  return (
    <header className="h-12 shrink-0 px-4 border-b border-atlas-border bg-atlas-bg/90 backdrop-blur flex items-center justify-between transition-colors duration-200 z-20">
      {/* Left: Sidebar toggle + Breadcrumb */}
      <div className="flex items-center gap-2.5 min-w-0">
        <button
          onClick={toggleSidebar}
          title="Toggle sidebar"
          className="p-1.5 rounded-lg text-atlas-muted hover:text-atlas-text hover:bg-atlas-surfaceHover transition-colors"
        >
          <PanelLeft className="w-4 h-4" />
        </button>

        <button
          onClick={() => setActivePage('home')}
          className="flex items-center gap-1.5 px-2 py-1 rounded-lg text-[13px] font-medium text-atlas-text hover:bg-atlas-surfaceHover transition-colors min-w-0"
        >
          <Home className="w-3.5 h-3.5 text-atlas-muted shrink-0" />
          <span className="truncate max-w-[260px]">{breadcrumbLabel}</span>
          <ChevronDown className="w-3.5 h-3.5 text-atlas-muted shrink-0" />
        </button>

        {/* Live Backend & MI300X GPU status badges */}
        <div className="hidden md:flex items-center gap-1.5 ml-2">
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium border ${
              apiOnline
                ? 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/30'
                : 'bg-rose-500/10 text-rose-600 dark:text-rose-400 border-rose-500/30'
            }`}
          >
            {apiOnline ? <Wifi className="w-3 h-3" /> : <WifiOff className="w-3 h-3" />}
            {apiOnline ? 'API :8000' : 'API Offline'}
          </span>
          {gpuOnline !== null && (
            <span
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium border ${
                gpuOnline
                  ? 'bg-amber-500/10 text-amber-600 dark:text-amber-400 border-amber-500/30'
                  : 'bg-atlas-card text-atlas-muted border-atlas-border'
              }`}
              title={
                gpuOnline
                  ? 'AMD Instinct MI300X Render Server online at :30000'
                  : 'MI300X tunnel offline — CPU PBR fallback active'
              }
            >
              <Cpu className="w-3 h-3" />
              {gpuOnline ? 'MI300X Ready' : 'CPU Fallback'}
            </span>
          )}
        </div>
      </div>

      {/* Right: Light/Dark Mode Toggle + Contact Support */}
      <div className="flex items-center gap-2">
        <button
          onClick={toggleTheme}
          aria-label="Toggle light or dark theme"
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-full text-xs font-medium bg-atlas-surface hover:bg-atlas-surfaceHover border border-atlas-border text-atlas-text transition-all shadow-sm"
        >
          {theme === 'dark' ? (
            <>
              <Sun className="w-3.5 h-3.5 text-amber-400" />
              <span className="hidden sm:inline">Light</span>
            </>
          ) : (
            <>
              <Moon className="w-3.5 h-3.5 text-indigo-500" />
              <span className="hidden sm:inline">Dark</span>
            </>
          )}
        </button>

        <a
          href="https://huggingface.co/vedantjadhav701/interior-layout-qwen2.5-7b-mi300x"
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[13px] text-atlas-muted hover:text-atlas-text hover:bg-atlas-surfaceHover transition-colors"
        >
          <HelpCircle className="w-4 h-4" />
          <span className="hidden sm:inline">Contact support</span>
        </a>
      </div>
    </header>
  );
};
