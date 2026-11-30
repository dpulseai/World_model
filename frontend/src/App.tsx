import { useCallback, useEffect, useState } from 'react';
import { AtlasSidebar } from './components/atlas/AtlasSidebar';
import { AtlasTopbar } from './components/atlas/AtlasTopbar';
import { AtlasHomeView } from './components/atlas/AtlasHomeView';
import { AtlasStudioView } from './components/atlas/AtlasStudioView';
import { AtlasLibraryView } from './components/atlas/AtlasLibraryView';
import { AtlasActivityView } from './components/atlas/AtlasActivityView';
import { AtlasDeveloperView } from './components/atlas/AtlasDeveloperView';
import { useAtlasStore } from './store/useAtlasStore';
import {
  checkBackendHealth,
  checkGpuHealth,
  getWorldSession,
  listWorldSessions,
} from './api/worldsApi';
import type { AtlasToolId, WorldGenMode } from './types/atlas';

export function App() {
  const {
    workspaceMode,
    activePage,
    setActivePage,
    setActiveTool,
    setBackendStatus,
    setSessionsData,
    setActiveSession,
    setIsLoadingSessions,
    pushActivity,
  } = useAtlasStore();

  const [studioGenMode, setStudioGenMode] = useState<WorldGenMode | undefined>(undefined);

  const refreshSessions = useCallback(async () => {
    setIsLoadingSessions(true);
    try {
      const data = await listWorldSessions();
      setSessionsData(data.sessions || [], data.styles || {});
    } catch {
      // Backend might be offline during pure frontend preview
    } finally {
      setIsLoadingSessions(false);
    }
  }, [setIsLoadingSessions, setSessionsData]);

  useEffect(() => {
    let mounted = true;
    (async () => {
      const [api, gpu] = await Promise.all([checkBackendHealth(), checkGpuHealth()]);
      if (!mounted) return;
      setBackendStatus(api.ok, gpu);
      if (api.ok) {
        await refreshSessions();
      }
    })();
    return () => {
      mounted = false;
    };
  }, [refreshSessions, setBackendStatus]);

  const handleOpenTool = (tool: AtlasToolId, presetMode?: string) => {
    setActiveTool(tool);
    if (presetMode) {
      setStudioGenMode(presetMode as WorldGenMode);
    } else if (tool === 'viewfinder') {
      setStudioGenMode('image_prompt');
    } else {
      setStudioGenMode('plan_2d_prompt');
    }
    setActivePage('studio');
  };

  const handleOpenSession = async (sessionId: string) => {
    try {
      const data = await getWorldSession(sessionId);
      setActiveSession(data);
      setActivePage('studio');
      pushActivity({
        tool:
          data.metadata.mode === 'plan_2d_prompt' || data.metadata.mode === 'text_only'
            ? 'chisel'
            : 'viewfinder',
        action: `Opened ${data.metadata.title}`,
        detail: `${data.metadata.num_frames} views • ${data.metadata.style_label}`,
        status: 'success',
      });
    } catch (err) {
      pushActivity({
        tool: 'chisel',
        action: 'Failed to open session',
        detail: err instanceof Error ? err.message : 'Unknown error',
        status: 'error',
      });
    }
  };

  return (
    <div className="flex w-screen h-screen bg-atlas-bg text-atlas-text overflow-hidden">
      <AtlasSidebar />

      <div className="flex-1 flex flex-col min-w-0 h-full overflow-hidden">
        <AtlasTopbar />

        {workspaceMode === 'developer' ? (
          <AtlasDeveloperView />
        ) : activePage === 'home' ? (
          <AtlasHomeView onOpenTool={handleOpenTool} onOpenSession={handleOpenSession} />
        ) : activePage === 'studio' ? (
          <AtlasStudioView
            initialGenMode={studioGenMode}
            onRefreshSessions={refreshSessions}
          />
        ) : activePage === 'library' ? (
          <AtlasLibraryView
            onOpenSession={handleOpenSession}
            onNewWorld={() => handleOpenTool('chisel', 'plan_2d_prompt')}
            onRefresh={refreshSessions}
          />
        ) : (
          <AtlasActivityView />
        )}
      </div>
    </div>
  );
}

export default App;
