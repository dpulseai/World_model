import { create } from 'zustand';
import { apiClient } from '../api/client';
import {
  JobStatus,
  Project,
  SceneGraph,
  SceneManifest,
  StyleConfig,
  Violation,
} from '../types';

interface TransformRecord {
  x: number;
  y: number;
  z: number;
  yaw_deg: number;
}

interface StudioState {
  project: Project | null;
  sceneGraph: SceneGraph | null;
  sceneManifest: SceneManifest | null;
  selectedItemId: string | null;
  transformMode: 'translate' | 'rotate';
  previousTransforms: Record<string, TransformRecord>;
  violations: Violation[];
  activeJob: JobStatus | null;
  renderJob: JobStatus | null;
  renderedImageUrl: string | null;
  renderedFidelityScore: number | null;
  styles: StyleConfig[];
  isLoading: boolean;
  errorMessage: string | null;

  // Actions
  setProject: (project: Project | null) => void;
  setSceneManifest: (manifest: SceneManifest | null) => void;
  selectItem: (id: string | null) => void;
  setTransformMode: (mode: 'translate' | 'rotate') => void;
  optimisticUpdateItem: (
    id: string,
    transform: Partial<TransformRecord>
  ) => void;
  commitItemTransform: (
    id: string,
    transform: Partial<TransformRecord>
  ) => Promise<boolean>;
  revertItem: (id: string) => void;
  clearViolations: () => void;
  setActiveJob: (job: JobStatus | null) => void;
  setRenderJob: (job: JobStatus | null) => void;
  setRenderResult: (url: string | null, ssim: number | null) => void;
  fetchStyles: () => Promise<void>;
  createAndTrackProject: (
    videoFile: File | null,
    ceilingHeightM: number,
    stylePrompt: string
  ) => Promise<string>;
  loadProjectById: (projectId: string) => Promise<void>;
}

export const useStudioStore = create<StudioState>((set, get) => ({
  project: null,
  sceneGraph: null,
  sceneManifest: null,
  selectedItemId: null,
  transformMode: 'translate',
  previousTransforms: {},
  violations: [],
  activeJob: null,
  renderJob: null,
  renderedImageUrl: null,
  renderedFidelityScore: null,
  styles: [],
  isLoading: false,
  errorMessage: null,

  setProject: (project) => {
    set({
      project,
      sceneGraph: project?.scene_graph ?? null,
      violations: [],
    });
  },

  setSceneManifest: (sceneManifest) => set({ sceneManifest }),

  selectItem: (selectedItemId) => set({ selectedItemId }),

  setTransformMode: (transformMode) => set({ transformMode }),

  optimisticUpdateItem: (id, transform) => {
    const { sceneGraph, sceneManifest } = get();
    if (!sceneGraph) return;

    // Update sceneGraph items
    const updatedFurniture = sceneGraph.furniture.map((item) => {
      if (item.id === id) {
        return {
          ...item,
          ...transform,
        };
      }
      return item;
    });

    // Update sceneManifest items if present
    let updatedManifest = sceneManifest;
    if (sceneManifest) {
      updatedManifest = {
        ...sceneManifest,
        items: sceneManifest.items.map((mItem) => {
          if (mItem.id === id) {
            const newPos: [number, number, number] = [
              transform.x ?? mItem.position[0],
              transform.y ?? mItem.position[1],
              transform.z ?? mItem.position[2],
            ];
            const newRot = transform.yaw_deg ?? mItem.rotation_deg;
            return {
              ...mItem,
              position: newPos,
              rotation_deg: newRot,
            };
          }
          return mItem;
        }),
      };
    }

    set({
      sceneGraph: {
        ...sceneGraph,
        furniture: updatedFurniture,
      },
      sceneManifest: updatedManifest,
    });
  },

  commitItemTransform: async (id, transform) => {
    const { project, sceneGraph, previousTransforms } = get();
    if (!project || !sceneGraph) return false;

    const currentItem = sceneGraph.furniture.find((f) => f.id === id);
    if (!currentItem) return false;

    // Cache pre-drag transform for potential rollback if not already recorded
    if (!previousTransforms[id]) {
      set({
        previousTransforms: {
          ...previousTransforms,
          [id]: {
            x: currentItem.x,
            y: currentItem.y,
            z: currentItem.z,
            yaw_deg: currentItem.yaw_deg,
          },
        },
      });
    }

    // Prepare updated list
    const updatedFurniture = sceneGraph.furniture.map((item) => {
      if (item.id === id) {
        return {
          ...item,
          ...transform,
        };
      }
      return item;
    });

    try {
      const response = await apiClient.patchLayout(project.project_id, updatedFurniture);

      if (response.verified) {
        // Successful update: update verified scene and clear violations
        set({
          violations: [],
          previousTransforms: {
            ...get().previousTransforms,
            [id]: {
              x: transform.x ?? currentItem.x,
              y: transform.y ?? currentItem.y,
              z: transform.z ?? currentItem.z,
              yaw_deg: transform.yaw_deg ?? currentItem.yaw_deg,
            },
          },
          project: {
            ...project,
            assembled_glb_uri: response.assembled_glb_uri || project.assembled_glb_uri,
            manifest_uri: response.manifest_uri || project.manifest_uri,
            scene_graph: {
              ...sceneGraph,
              furniture: updatedFurniture,
              verified: true,
            },
          },
          sceneGraph: {
            ...sceneGraph,
            furniture: updatedFurniture,
            verified: true,
          },
        });
        return true;
      } else {
        // Geometric rule violations: record violations to highlight offending items in red
        set({
          violations: response.violations,
        });
        return false;
      }
    } catch (e: any) {
      set({
        errorMessage: e.message || 'Failed to update layout',
      });
      return false;
    }
  },

  revertItem: (id) => {
    const { sceneGraph, sceneManifest, previousTransforms } = get();
    const prev = previousTransforms[id];
    if (!prev || !sceneGraph) return;

    // Revert in sceneGraph
    const revertedFurniture = sceneGraph.furniture.map((item) => {
      if (item.id === id) {
        return {
          ...item,
          x: prev.x,
          y: prev.y,
          z: prev.z,
          yaw_deg: prev.yaw_deg,
        };
      }
      return item;
    });

    // Revert in manifest
    let revertedManifest = sceneManifest;
    if (sceneManifest) {
      revertedManifest = {
        ...sceneManifest,
        items: sceneManifest.items.map((mItem) => {
          if (mItem.id === id) {
            return {
              ...mItem,
              position: [prev.x, prev.y, prev.z],
              rotation_deg: prev.yaw_deg,
            };
          }
          return mItem;
        }),
      };
    }

    set({
      sceneGraph: {
        ...sceneGraph,
        furniture: revertedFurniture,
        verified: true,
      },
      sceneManifest: revertedManifest,
      violations: [],
    });
  },

  clearViolations: () => set({ violations: [] }),

  setActiveJob: (activeJob) => set({ activeJob }),

  setRenderJob: (renderJob) => set({ renderJob }),

  setRenderResult: (renderedImageUrl, renderedFidelityScore) =>
    set({ renderedImageUrl, renderedFidelityScore }),

  fetchStyles: async () => {
    try {
      const { styles } = await apiClient.getStyles();
      set({ styles });
    } catch (e: any) {
      console.warn('Could not fetch styles:', e);
    }
  },

  createAndTrackProject: async (videoFile, ceilingHeightM, stylePrompt) => {
    set({ isLoading: true, errorMessage: null, violations: [] });

    try {
      const { project_id, job_id } = await apiClient.createProject(
        videoFile,
        ceilingHeightM,
        stylePrompt
      );

      // Subscribe to WebSocket progress
      apiClient.subscribeToJob(
        job_id,
        (jobUpdate) => {
          set({ activeJob: jobUpdate });
          if (jobUpdate.status === 'completed') {
            get().loadProjectById(project_id);
          } else if (jobUpdate.status === 'failed') {
            set({
              isLoading: false,
              errorMessage: jobUpdate.error_message || 'Pipeline failed',
            });
          }
        },
        (err) => {
          console.warn('WS error:', err);
        }
      );

      return project_id;
    } catch (e: any) {
      set({ isLoading: false, errorMessage: e.message || 'Creation failed' });
      throw e;
    }
  },

  loadProjectById: async (projectId: string) => {
    set({ isLoading: true, errorMessage: null });
    try {
      const proj = await apiClient.getProject(projectId);

      // Load manifest if available
      let manifest: SceneManifest | null = null;
      if (proj.manifest_uri) {
        try {
          manifest = await apiClient.getManifest(proj.manifest_uri);
        } catch (e) {
          console.warn('Could not fetch manifest:', e);
        }
      }

      // Populate pre-drag transform cache
      const prevTransforms: Record<string, TransformRecord> = {};
      if (proj.scene_graph?.furniture) {
        for (const item of proj.scene_graph.furniture) {
          prevTransforms[item.id] = {
            x: item.x,
            y: item.y,
            z: item.z,
            yaw_deg: item.yaw_deg,
          };
        }
      }

      set({
        project: proj,
        sceneGraph: proj.scene_graph ?? null,
        sceneManifest: manifest,
        previousTransforms: prevTransforms,
        isLoading: false,
      });
    } catch (e: any) {
      set({
        isLoading: false,
        errorMessage: e.message || `Failed to load project ${projectId}`,
      });
    }
  },
}));
