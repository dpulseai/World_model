export type AtlasToolId = 'viewfinder' | 'chisel' | 'relight' | 'splat_to_mesh';
export type AtlasPage = 'home' | 'studio' | 'library' | 'activity';
export type WorkspaceMode = 'studio' | 'developer';
export type ThemeMode = 'dark' | 'light';
export type WorldGenMode =
  | 'plan_2d_prompt'
  | 'image_prompt'
  | 'panorama_prompt'
  | 'video_prompt'
  | 'text_only';

export interface WorldSessionMeta {
  session_id: string;
  title: string;
  mode: WorldGenMode | string;
  style_preset: string;
  style_label: string;
  thumb?: string;
  num_frames: number;
  num_rooms?: number;
  prompt?: string;
  upload_path?: string;
  created_at?: string;
  updated_at?: string;
}

export interface ProxyBufferPart {
  positions: number[];
  normals: number[];
  uvs: number[];
  indices: number[];
}

export interface WorldFrame {
  roomName: string;
  thumb: string;
  rgbTexture?: string;
  gridW?: number;
  gridH?: number;
  depthGrid?: number[];
  intrinsics: {
    width: number;
    height: number;
    fx: number;
    fy: number;
    cx: number;
    cy: number;
  };
  extrinsics: {
    position: [number, number, number];
    quaternion: [number, number, number, number];
  };
}

export interface WorldPayload {
  numPoints: number;
  positions: number[];
  colors: number[];
  rooms?: Array<{
    name?: string;
    category?: string;
    area_sqm?: number;
    [key: string]: unknown;
  }>;
  proxyMesh?: {
    modeType?: string;
    atlasTexture: string;
    interior?: ProxyBufferPart;
    ceiling?: ProxyBufferPart;
  };
  frames: WorldFrame[];
}

export interface WorldSessionResponse {
  metadata: WorldSessionMeta;
  world: WorldPayload;
  ok?: boolean;
  edited_item?: {
    room: string;
    category: string;
    x: number;
    z: number;
    yaw_deg: number;
  };
}

export interface CameraKeyframe {
  position: [number, number, number];
  quaternion: [number, number, number, number];
}

export interface ActivityLogEntry {
  id: string;
  timestamp: string;
  tool: AtlasToolId;
  action: string;
  detail: string;
  status: 'success' | 'running' | 'error';
}
