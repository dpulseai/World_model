import type { AtlasToolId } from '../types/atlas';

export interface AtlasToolConfig {
  id: AtlasToolId;
  name: string;
  group: 'Atlas' | 'Splat tools';
  subtitle: string;
  shortDesc: string;
  ctaLabel: string;
  accentHex: string;
  accentTextClass: string;
  accentBgClass: string;
  accentBorderClass: string;
  ctaButtonClass: string;
  step1Desc: string;
  inputFormats: string[];
  step2Desc: string;
  step3Desc: string;
  outputFormats: string[];
}

export const ATLAS_TOOLS: Record<AtlasToolId, AtlasToolConfig> = {
  viewfinder: {
    id: 'viewfinder',
    name: 'Viewfinder',
    group: 'Atlas',
    subtitle: 'Images to scene',
    shortDesc: 'Images to scene',
    ctaLabel: 'Open Viewfinder',
    accentHex: '#818CF8',
    accentTextClass: 'text-indigo-500 dark:text-indigo-400',
    accentBgClass: 'bg-indigo-500/15',
    accentBorderClass: 'border-indigo-500/40',
    ctaButtonClass:
      'bg-indigo-600 hover:bg-indigo-500 text-white dark:bg-indigo-500/90 dark:hover:bg-indigo-500',
    step1Desc: 'Photos, 360° panoramas & walkthrough videos',
    inputFormats: ['JPG', 'PNG', '360° PANO', 'MP4', 'MOV'],
    step2Desc: 'Estimates metric depth & camera poses into 3D worlds',
    step3Desc: 'Watertight RGB-D meshes & Gaussian splats',
    outputFormats: ['PLY', 'GLB', 'ZIP', 'EXR'],
  },
  chisel: {
    id: 'chisel',
    name: 'Chisel',
    group: 'Atlas',
    subtitle: 'Agentic 3D environment builder',
    shortDesc: 'Agentic 3D environment builder',
    ctaLabel: 'Open Chisel',
    accentHex: '#2DD4BF',
    accentTextClass: 'text-teal-600 dark:text-teal-400',
    accentBgClass: 'bg-teal-500/15',
    accentBorderClass: 'border-teal-500/40',
    ctaButtonClass:
      'bg-teal-600 hover:bg-teal-500 text-white dark:bg-teal-600 dark:hover:bg-teal-500',
    step1Desc: '2D floor plans, CAD blueprints & text prompts',
    inputFormats: ['2D PLAN', 'JPG', 'PNG', 'PROMPT', 'JSON'],
    step2Desc: 'Extrudes Shapely-verified rooms, doors & furniture',
    step3Desc: 'Metric 3D proxy worlds & interactive layouts',
    outputFormats: ['GLB', 'JSON', 'PLY', 'GIF'],
  },
  relight: {
    id: 'relight',
    name: 'Relight',
    group: 'Splat tools',
    subtitle: 'Add shadows and more',
    shortDesc: 'Add shadows and m...',
    ctaLabel: 'Open Relight',
    accentHex: '#EAB308',
    accentTextClass: 'text-amber-600 dark:text-amber-400',
    accentBgClass: 'bg-amber-500/15',
    accentBorderClass: 'border-amber-500/40',
    ctaButtonClass:
      'bg-amber-600 hover:bg-amber-500 text-white dark:bg-[#7A6318] dark:hover:bg-[#8E731C] dark:text-amber-100',
    step1Desc: 'Splats, PBR meshes',
    inputFormats: ['PLY', 'SPZ', 'GLB', 'glTF', 'OBJ', 'FBX'],
    step2Desc: 'Adds point, spot and area lights with shadows',
    step3Desc: 'Relit splats, PBR splats',
    outputFormats: ['PLY', 'SPZ'],
  },
  splat_to_mesh: {
    id: 'splat_to_mesh',
    name: 'Splat to mesh',
    group: 'Splat tools',
    subtitle: 'Create colliders and textures',
    shortDesc: 'Create colliders and textures',
    ctaLabel: 'Open Splat to mesh',
    accentHex: '#F472B6',
    accentTextClass: 'text-pink-600 dark:text-pink-400',
    accentBgClass: 'bg-pink-500/15',
    accentBorderClass: 'border-pink-500/40',
    ctaButtonClass:
      'bg-pink-600 hover:bg-pink-500 text-white dark:bg-pink-600/90 dark:hover:bg-pink-500',
    step1Desc: 'Projective UV views & splat point clouds',
    inputFormats: ['PLY', 'SPZ', 'EXR', 'JSON'],
    step2Desc: 'Bakes 1024px UV atlas textures & watertight colliders',
    step3Desc: 'Textured GLB meshes, Viewfinder ZIP & flythrough GIF',
    outputFormats: ['GLB', 'ZIP', 'JSON', 'GIF'],
  },
};

export const ATLAS_TOOL_LIST: AtlasToolConfig[] = [
  ATLAS_TOOLS.viewfinder,
  ATLAS_TOOLS.chisel,
  ATLAS_TOOLS.relight,
  ATLAS_TOOLS.splat_to_mesh,
];
