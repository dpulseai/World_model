import type { CameraKeyframe, WorldGenMode, WorldSessionMeta, WorldSessionResponse } from '../types/atlas';

export const API_BASE =
  typeof window !== 'undefined' && window.location.port === '8000'
    ? ''
    : 'http://127.0.0.1:8000';

export const GPU_HEALTH_URL = 'http://127.0.0.1:30000/health';

export async function checkBackendHealth(): Promise<{ ok: boolean; detail?: Record<string, unknown> }> {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) return { ok: false };
    const detail = await res.json();
    return { ok: true, detail };
  } catch {
    return { ok: false };
  }
}

export async function checkGpuHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/gpu-health`);
    if (!res.ok) return false;
    const data = await res.json();
    return Boolean(data.online);
  } catch {
    return false;
  }
}

export async function listWorldSessions(): Promise<{
  sessions: WorldSessionMeta[];
  styles: Record<string, string>;
}> {
  const res = await fetch(`${API_BASE}/api/worlds`);
  if (!res.ok) throw new Error(`Failed to load sessions (${res.status})`);
  return res.json();
}

export async function getWorldSession(sessionId: string): Promise<WorldSessionResponse> {
  const res = await fetch(`${API_BASE}/api/worlds/${encodeURIComponent(sessionId)}`);
  if (!res.ok) throw new Error(`Session not found (${res.status})`);
  return res.json();
}

export async function generateWorld(params: {
  mode: WorldGenMode;
  prompt: string;
  stylePreset: string;
  file?: File | null;
}): Promise<WorldSessionResponse> {
  const fd = new FormData();
  fd.append('mode', params.mode);
  fd.append('prompt', params.prompt);
  fd.append('style_preset', params.stylePreset);
  if (params.file) fd.append('file', params.file);

  const res = await fetch(`${API_BASE}/api/worlds/generate`, {
    method: 'POST',
    body: fd,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || `Generation failed (${res.status})`);
  }
  return data;
}

export async function customizeWorldStyle(
  sessionId: string,
  stylePreset: string,
  prompt = ''
): Promise<WorldSessionResponse> {
  const fd = new FormData();
  fd.append('style_preset', stylePreset);
  fd.append('prompt', prompt);
  const res = await fetch(`${API_BASE}/api/worlds/${encodeURIComponent(sessionId)}/customize`, {
    method: 'POST',
    body: fd,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `Customize failed (${res.status})`);
  return data;
}

export async function renderWorldPhotoreal(
  sessionId: string,
  prompt = ''
): Promise<WorldSessionResponse> {
  const fd = new FormData();
  fd.append('prompt', prompt);
  const res = await fetch(`${API_BASE}/api/worlds/${encodeURIComponent(sessionId)}/render_photoreal`, {
    method: 'POST',
    body: fd,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `MI300X render failed (${res.status})`);
  return data;
}

export async function editWorldFurniture(
  sessionId: string,
  payload: {
    item_category: string;
    dx: number;
    dz: number;
    dyaw_deg: number;
    room_name?: string;
  }
): Promise<WorldSessionResponse> {
  const res = await fetch(`${API_BASE}/api/worlds/${encodeURIComponent(sessionId)}/edit`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(
      typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || data)
    );
  }
  return data;
}

export async function renderCameraPathGif(
  sessionId: string,
  keys: CameraKeyframe[]
): Promise<Blob> {
  const res = await fetch(`${API_BASE}/api/worlds/${encodeURIComponent(sessionId)}/render_path_gif`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(keys),
  });
  if (!res.ok) throw new Error(`Path GIF failed (${res.status})`);
  return res.blob();
}

export function getExportZipUrl(sessionId: string): string {
  return `${API_BASE}/api/worlds/${encodeURIComponent(sessionId)}/export`;
}

export function getExportGlbUrl(sessionId: string): string {
  return `${API_BASE}/api/worlds/${encodeURIComponent(sessionId)}/export_glb`;
}

export function getLayoutJsonUrl(sessionId: string): string {
  return `${API_BASE}/api/worlds/${encodeURIComponent(sessionId)}/layout.json`;
}

export function getFlythroughGifUrl(sessionId: string): string {
  return `${API_BASE}/api/worlds/${encodeURIComponent(sessionId)}/flythrough.gif`;
}
