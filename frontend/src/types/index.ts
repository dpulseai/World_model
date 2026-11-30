export type FurnitureCategory =
  | 'bed'
  | 'wardrobe'
  | 'sofa'
  | 'dining_table'
  | 'chair'
  | 'coffee_table'
  | 'tv_unit'
  | 'bookshelf'
  | 'nightstand'
  | 'desk'
  | 'dresser'
  | 'armchair'
  | 'side_table'
  | 'other';

export type OpeningKind = 'door' | 'window';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface Opening {
  kind: OpeningKind;
  wall_index: number;
  center: Vec3;
  width: number;
  height: number;
  sill_height?: number;
  swing_arc_xz?: [number, number][] | null;
}

export interface WallSegment {
  vertices_xz: [number, number][];
  height: number;
  normal_xz: [number, number];
}

export interface RoomShell {
  room_id: string;
  ceiling_height: number;
  floor_polygon_xz: [number, number][];
  walls: WallSegment[];
  openings: Opening[];
  bounding_box_min?: Vec3;
  bounding_box_max?: Vec3;
  scale_ref_note?: string;
}

export interface FurnitureItem {
  id: string;
  category: FurnitureCategory;
  style_tags: string[];
  x: number;
  y: number;
  z: number;
  width: number;
  depth: number;
  height: number;
  yaw_deg: number;
  glb_url?: string | null;
  catalog_match_score?: number | null;
}

export interface SceneGraph {
  room: RoomShell;
  furniture: FurnitureItem[];
  style_prompt: string;
  verified: boolean;
  version: number;
}

export interface Project {
  project_id: string;
  name: string;
  status: string;
  ceiling_height_m: number;
  style_prompt: string;
  room_shell_uri?: string | null;
  room_shell_json_uri?: string | null;
  assembled_glb_uri?: string | null;
  manifest_uri?: string | null;
  scene_graph?: SceneGraph | null;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface JobStatus {
  job_id: string;
  project_id: string;
  job_type: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress_pct: number;
  stage_message: string;
  result_uri?: string | null;
  error_message?: string | null;
  metadata?: Record<string, any> | null;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface StyleConfig {
  style_id: string;
  name: string;
  trigger_token: string;
  recommended_scale: number;
  description: string;
}

export interface Violation {
  rule: string;
  item_ids: string[];
  message: string;
}

export interface LayoutUpdateResponse {
  verified: boolean;
  message: string;
  assembled_glb_uri?: string | null;
  manifest_uri?: string | null;
  violations: Violation[];
}

export interface SceneManifestItem {
  id: string;
  category: string;
  glb_url: string;
  transform_matrix: number[][];
  bbox_min: number[];
  bbox_max: number[];
  position: [number, number, number];
  rotation_deg: number;
  dimensions: [number, number, number];
}

export interface SceneManifest {
  scene_name: string;
  assembled_glb: string;
  room_shell_glb: string;
  items: SceneManifestItem[];
}
