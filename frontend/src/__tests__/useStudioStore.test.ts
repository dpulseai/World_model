import { describe, it, expect, vi, beforeEach } from 'vitest';
import { useStudioStore } from '../store/useStudioStore';
import { apiClient } from '../api/client';
import { FurnitureCategory, Project, SceneGraph } from '../types';

describe('useStudioStore', () => {
  const mockSceneGraph: SceneGraph = {
    room: {
      room_id: 'test_room',
      ceiling_height: 2.8,
      floor_polygon_xz: [
        [0, 0],
        [5, 0],
        [5, 4],
        [0, 4],
      ],
      walls: [],
      openings: [],
    },
    furniture: [
      {
        id: 'bed_1',
        category: 'bed' as FurnitureCategory,
        style_tags: ['modern'],
        x: 2.5,
        y: 0.0,
        z: 1.5,
        width: 1.8,
        depth: 2.0,
        height: 0.6,
        yaw_deg: 0.0,
      },
      {
        id: 'wardrobe_1',
        category: 'wardrobe' as FurnitureCategory,
        style_tags: ['oak'],
        x: 0.5,
        y: 0.0,
        z: 3.0,
        width: 1.2,
        depth: 0.6,
        height: 2.0,
        yaw_deg: 270.0,
      },
    ],
    style_prompt: 'Modern interior',
    verified: true,
    version: 1,
  };

  const mockProject: Project = {
    project_id: 'proj_test_123',
    name: 'Test Living Room',
    status: 'completed',
    ceiling_height_m: 2.8,
    style_prompt: 'Modern interior',
    scene_graph: mockSceneGraph,
  };

  beforeEach(() => {
    vi.restoreAllMocks();
    useStudioStore.setState({
      project: mockProject,
      sceneGraph: mockSceneGraph,
      sceneManifest: null,
      selectedItemId: 'bed_1',
      transformMode: 'translate',
      previousTransforms: {
        bed_1: { x: 2.5, y: 0.0, z: 1.5, yaw_deg: 0.0 },
      },
      violations: [],
      errorMessage: null,
    });
  });

  it('optimistically updates item coordinates in sceneGraph', () => {
    const store = useStudioStore.getState();
    store.optimisticUpdateItem('bed_1', { x: 2.6, z: 1.7 });

    const updated = useStudioStore.getState().sceneGraph?.furniture.find((f) => f.id === 'bed_1');
    expect(updated?.x).toBe(2.6);
    expect(updated?.z).toBe(1.7);
  });

  it('handles collision rejection by setting violations and allowing one-click revert', async () => {
    // Mock patchLayout returning rejection
    vi.spyOn(apiClient, 'patchLayout').mockResolvedValueOnce({
      verified: false,
      message: 'Layout rejected: 1 collision violation',
      violations: [
        {
          rule: 'pairwise_collision',
          item_ids: ['bed_1', 'wardrobe_1'],
          message: "bed 'bed_1' collides with wardrobe 'wardrobe_1'",
        },
      ],
    });

    const store = useStudioStore.getState();
    const success = await store.commitItemTransform('bed_1', { x: 0.6, z: 3.0 });

    expect(success).toBe(false);

    // Violations should be populated
    const stateWithViolation = useStudioStore.getState();
    expect(stateWithViolation.violations.length).toBe(1);
    expect(stateWithViolation.violations[0].rule).toBe('pairwise_collision');

    // Trigger one-click revert
    stateWithViolation.revertItem('bed_1');

    const revertedState = useStudioStore.getState();
    const revertedItem = revertedState.sceneGraph?.furniture.find((f) => f.id === 'bed_1');

    // Coordinates should be restored to initial (x: 2.5, z: 1.5)
    expect(revertedItem?.x).toBe(2.5);
    expect(revertedItem?.z).toBe(1.5);
    // Violations should be cleared
    expect(revertedState.violations.length).toBe(0);
  });

  it('handles valid layout updates by clearing violations and updating scene state', async () => {
    vi.spyOn(apiClient, 'patchLayout').mockResolvedValueOnce({
      verified: true,
      message: 'Layout verified and updated successfully',
      assembled_glb_uri: '/artifacts/proj_test_123/assembled_updated.glb',
      manifest_uri: '/artifacts/proj_test_123/manifest_updated.json',
      violations: [],
    });

    const store = useStudioStore.getState();
    const success = await store.commitItemTransform('bed_1', { x: 2.55, z: 1.55 });

    expect(success).toBe(true);

    const state = useStudioStore.getState();
    expect(state.violations.length).toBe(0);
    expect(state.sceneGraph?.verified).toBe(true);
    expect(state.project?.assembled_glb_uri).toBe(
      '/artifacts/proj_test_123/assembled_updated.glb'
    );
  });
});
