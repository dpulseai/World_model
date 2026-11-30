import { create } from 'zustand';
import type {
  ActivityLogEntry,
  AtlasPage,
  AtlasToolId,
  ThemeMode,
  WorldSessionMeta,
  WorldSessionResponse,
  WorkspaceMode,
} from '../types/atlas';

const THEME_STORAGE_KEY = 'atlas_theme_mode';

function getInitialTheme(): ThemeMode {
  if (typeof window === 'undefined') return 'dark';
  const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
  if (saved === 'light' || saved === 'dark') return saved;
  return 'dark';
}

function applyThemeClass(theme: ThemeMode) {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  if (theme === 'dark') {
    root.classList.add('dark');
  } else {
    root.classList.remove('dark');
  }
  window.localStorage.setItem(THEME_STORAGE_KEY, theme);
}

interface AtlasState {
  theme: ThemeMode;
  workspaceMode: WorkspaceMode;
  activePage: AtlasPage;
  activeTool: AtlasToolId;
  sidebarCollapsed: boolean;
  projectName: string;
  credits: number;

  apiOnline: boolean | null;
  gpuOnline: boolean | null;
  sessions: WorldSessionMeta[];
  styles: Record<string, string>;
  activeSession: WorldSessionResponse | null;
  isLoadingSessions: boolean;
  activityLog: ActivityLogEntry[];

  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;
  setWorkspaceMode: (mode: WorkspaceMode) => void;
  setActivePage: (page: AtlasPage) => void;
  setActiveTool: (tool: AtlasToolId) => void;
  toggleSidebar: () => void;
  setProjectName: (name: string) => void;
  addCredits: (amount: number) => void;
  setBackendStatus: (apiOnline: boolean, gpuOnline?: boolean) => void;
  setSessionsData: (sessions: WorldSessionMeta[], styles: Record<string, string>) => void;
  setActiveSession: (session: WorldSessionResponse | null) => void;
  setIsLoadingSessions: (loading: boolean) => void;
  pushActivity: (entry: Omit<ActivityLogEntry, 'id' | 'timestamp'>) => void;
}

const initialTheme = getInitialTheme();
applyThemeClass(initialTheme);

export const useAtlasStore = create<AtlasState>((set) => ({
  theme: initialTheme,
  workspaceMode: 'studio',
  activePage: 'home',
  activeTool: 'relight',
  sidebarCollapsed: false,
  projectName: 'My project',
  credits: 1685,

  apiOnline: null,
  gpuOnline: null,
  sessions: [],
  styles: {
    modern_luxury: 'Modern Luxury',
    japandi: 'Japandi Zen',
    scandinavian: 'Scandinavian Light',
    industrial: 'Industrial Loft',
    budget_3bhk: 'Contemporary 3BHK',
  },
  activeSession: null,
  isLoadingSessions: false,
  activityLog: [
    {
      id: 'init-1',
      timestamp: 'Just now',
      tool: 'chisel',
      action: 'Atlas Engine Ready',
      detail: 'Shapely geometric verifier + Three.js projective UV baker initialized.',
      status: 'success',
    },
  ],

  setTheme: (theme) => {
    applyThemeClass(theme);
    set({ theme });
  },
  toggleTheme: () =>
    set((state) => {
      const next: ThemeMode = state.theme === 'dark' ? 'light' : 'dark';
      applyThemeClass(next);
      return { theme: next };
    }),
  setWorkspaceMode: (workspaceMode) => set({ workspaceMode }),
  setActivePage: (activePage) => set({ activePage }),
  setActiveTool: (activeTool) => set({ activeTool }),
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setProjectName: (projectName) => set({ projectName }),
  addCredits: (amount) => set((s) => ({ credits: s.credits + amount })),
  setBackendStatus: (apiOnline, gpuOnline) =>
    set((s) => ({
      apiOnline,
      gpuOnline: gpuOnline !== undefined ? gpuOnline : s.gpuOnline,
    })),
  setSessionsData: (sessions, styles) => set({ sessions, styles }),
  setActiveSession: (activeSession) => set({ activeSession }),
  setIsLoadingSessions: (isLoadingSessions) => set({ isLoadingSessions }),
  pushActivity: (entry) =>
    set((s) => ({
      activityLog: [
        {
          ...entry,
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
        },
        ...s.activityLog.slice(0, 29),
      ],
    })),
}));
