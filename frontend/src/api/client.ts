import {
  FurnitureItem,
  JobStatus,
  LayoutUpdateResponse,
  Project,
  SceneManifest,
  StyleConfig,
} from '../types';

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export const WS_BASE_URL = API_BASE_URL.replace(/^http/, 'ws');

export function resolveAssetUrl(uri?: string | null): string {
  if (!uri) return '';
  if (uri.startsWith('http://') || uri.startsWith('https://')) {
    return uri;
  }
  // If it's a relative artifacts path like /artifacts/...
  const clean = uri.startsWith('/') ? uri : `/${uri}`;
  return `${API_BASE_URL}${clean}`;
}

export const apiClient = {
  /**
   * Create a new interior design project and enqueue 3D reconstruction + layout.
   */
  async createProject(
    videoFile: File | null,
    ceilingHeightM: number = 2.8,
    stylePrompt: string = 'Modern warm minimalist interior with oak finishes'
  ): Promise<{ project_id: string; job_id: string; status: string; message: string }> {
    const formData = new FormData();
    formData.append('name', `Interior Project ${new Date().toLocaleTimeString()}`);
    formData.append('ceiling_height_m', ceilingHeightM.toString());
    formData.append('style_prompt', stylePrompt);
    if (videoFile) {
      formData.append('video', videoFile);
    }

    const res = await fetch(`${API_BASE_URL}/api/v1/projects`, {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Failed to create project');
    }
    return res.json();
  },

  /**
   * Retrieve project details, scene graph, and asset URIs.
   */
  async getProject(projectId: string): Promise<Project> {
    const res = await fetch(`${API_BASE_URL}/api/v1/projects/${projectId}`);
    if (!res.ok) {
      throw new Error(`Failed to fetch project: ${res.statusText}`);
    }
    return res.json();
  },

  /**
   * Retrieve parsed scene manifest JSON.
   */
  async getManifest(manifestUri: string): Promise<SceneManifest> {
    const url = resolveAssetUrl(manifestUri);
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to fetch manifest from ${url}: ${res.statusText}`);
    }
    return res.json();
  },

  /**
   * Update furniture placements with Stage 2 geometric re-verification.
   */
  async patchLayout(
    projectId: string,
    updatedItems: FurnitureItem[]
  ): Promise<LayoutUpdateResponse> {
    const res = await fetch(`${API_BASE_URL}/api/v1/projects/${projectId}/layout`, {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ furniture: updatedItems }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Layout update request failed');
    }
    return res.json();
  },

  /**
   * Enqueue Stage 4 photorealistic render using depth & normal camera buffers.
   */
  async triggerRender(
    projectId: string,
    depthBlob: Blob,
    normalBlob: Blob,
    styleId: string = 'japandi',
    prompt: string = 'Photorealistic view of furnished room with natural morning light',
    width: number = 1024,
    height: number = 1024
  ): Promise<{ job_id: string; project_id: string; status: string; message: string }> {
    const formData = new FormData();
    formData.append('depth_map', depthBlob, 'depth.png');
    formData.append('normal_map', normalBlob, 'normal.png');
    formData.append('style_id', styleId);
    formData.append('prompt', prompt);
    formData.append('width', width.toString());
    formData.append('height', height.toString());

    const res = await fetch(`${API_BASE_URL}/api/v1/projects/${projectId}/render`, {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Render dispatch failed');
    }
    return res.json();
  },

  /**
   * List available Style LoRAs.
   */
  async getStyles(): Promise<{ styles: StyleConfig[] }> {
    const res = await fetch(`${API_BASE_URL}/api/v1/styles`);
    if (!res.ok) {
      throw new Error(`Failed to fetch styles: ${res.statusText}`);
    }
    return res.json();
  },

  /**
   * Connect to real-time WebSocket push updates for an asynchronous job.
   */
  subscribeToJob(
    jobId: string,
    onUpdate: (job: JobStatus) => void,
    onError?: (error: any) => void
  ): () => void {
    let isCleanedUp = false;
    const ws = new WebSocket(`${WS_BASE_URL}/ws/jobs/${jobId}`);

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.error) {
          if (onError) onError(new Error(data.error));
          return;
        }
        onUpdate(data as JobStatus);
        if (data.status === 'completed' || data.status === 'failed') {
          ws.close();
        }
      } catch (e) {
        if (onError) onError(e);
      }
    };

    ws.onerror = (e) => {
      if (!isCleanedUp && onError) {
        onError(e);
      }
    };

    return () => {
      isCleanedUp = true;
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
    };
  },
};
