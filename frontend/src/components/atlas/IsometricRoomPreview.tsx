import React from 'react';
import type { AtlasToolId } from '../../types/atlas';

interface IsometricRoomPreviewProps {
  tool: AtlasToolId;
}

/**
 * Stylized isometric 3D interior diorama matching the World Labs Atlas hero visual,
 * adapting its lighting/overlay to the currently selected tool and light/dark theme.
 */
export const IsometricRoomPreview: React.FC<IsometricRoomPreviewProps> = ({ tool }) => {
  const isRelight = tool === 'relight';
  const isChisel = tool === 'chisel';
  const isViewfinder = tool === 'viewfinder';
  const isSplatMesh = tool === 'splat_to_mesh';

  const glowColor = isRelight
    ? '#f59e0b'
    : isChisel
    ? '#14b8a6'
    : isViewfinder
    ? '#818cf8'
    : '#f472b6';

  return (
    <div className="relative w-full h-full flex items-center justify-center select-none">
      <svg
        viewBox="0 0 520 420"
        className="w-full max-w-[460px] h-auto drop-shadow-2xl"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <radialGradient id="lampGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={glowColor} stopOpacity={isRelight ? '0.68' : '0.32'} />
            <stop offset="45%" stopColor={glowColor} stopOpacity={isRelight ? '0.24' : '0.1'} />
            <stop offset="100%" stopColor={glowColor} stopOpacity="0" />
          </radialGradient>

          <linearGradient id="wallLeft" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="currentColor" stopOpacity="0.22" />
            <stop offset="100%" stopColor="currentColor" stopOpacity="0.09" />
          </linearGradient>

          <linearGradient id="wallRight" x1="1" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="currentColor" stopOpacity="0.18" />
            <stop offset="100%" stopColor="currentColor" stopOpacity="0.06" />
          </linearGradient>

          <linearGradient id="floorGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="currentColor" stopOpacity="0.16" />
            <stop offset="100%" stopColor="currentColor" stopOpacity="0.05" />
          </linearGradient>
        </defs>

        {/* Floor slab */}
        <polygon
          points="260,395 60,280 260,165 460,280"
          className="text-stone-700 dark:text-amber-200/80"
          fill="url(#floorGrad)"
          stroke="currentColor"
          strokeOpacity="0.35"
          strokeWidth="1.5"
        />
        {/* Floor slab thickness */}
        <polygon
          points="60,280 260,395 260,407 60,292"
          className="fill-stone-400/30 dark:fill-zinc-800/90 stroke-stone-500/40 dark:stroke-zinc-600/60"
          strokeWidth="1.2"
        />
        <polygon
          points="260,395 460,280 460,292 260,407"
          className="fill-stone-500/30 dark:fill-zinc-900/90 stroke-stone-500/40 dark:stroke-zinc-600/60"
          strokeWidth="1.2"
        />

        {/* Back-left wall */}
        <polygon
          points="60,280 60,115 260,12 260,165"
          className="text-amber-900 dark:text-amber-500"
          fill="url(#wallLeft)"
          stroke="currentColor"
          strokeOpacity="0.35"
          strokeWidth="1.5"
        />

        {/* Back-right wall */}
        <polygon
          points="260,165 260,12 460,115 460,280"
          className="text-amber-800 dark:text-amber-400"
          fill="url(#wallRight)"
          stroke="currentColor"
          strokeOpacity="0.35"
          strokeWidth="1.5"
        />

        {/* Window on back-left wall */}
        <polygon
          points="105,212 105,120 185,78 185,170"
          className="fill-sky-900/20 dark:fill-slate-950/80 stroke-stone-600/60 dark:stroke-zinc-500/70"
          strokeWidth="1.5"
        />
        <line x1="145" y1="99" x2="145" y2="191" className="stroke-stone-600/50 dark:stroke-zinc-500/60" strokeWidth="1.2" />
        <line x1="105" y1="166" x2="185" y2="124" className="stroke-stone-600/50 dark:stroke-zinc-500/60" strokeWidth="1.2" />

        {/* Framed artwork on back-right wall */}
        <polygon
          points="318,125 318,75 384,109 384,159"
          className="fill-stone-300/40 dark:fill-zinc-800/80 stroke-stone-600/60 dark:stroke-zinc-500/80"
          strokeWidth="1.4"
        />

        {/* Rug on floor */}
        <polygon
          points="260,350 155,290 260,230 365,290"
          className="fill-amber-900/15 dark:fill-amber-700/20 stroke-amber-800/35 dark:stroke-amber-500/35"
          strokeWidth="1.2"
        />

        {/* Ambient / Point light glow */}
        <ellipse cx="220" cy="252" rx="135" ry="90" fill="url(#lampGlow)" />

        {/* Chisel metric grid overlay */}
        {isChisel && (
          <g stroke="#14b8a6" strokeOpacity="0.32" strokeWidth="1">
            <line x1="110" y1="251" x2="310" y2="366" />
            <line x1="160" y1="222" x2="360" y2="337" />
            <line x1="210" y1="193" x2="410" y2="308" />
            <line x1="110" y1="308" x2="310" y2="193" />
            <line x1="160" y1="337" x2="360" y2="222" />
            <line x1="210" y1="366" x2="410" y2="251" />
          </g>
        )}

        {/* Sofa against back-right wall */}
        <g className="stroke-stone-700/70 dark:stroke-zinc-400/70" strokeWidth="1.3">
          {/* Sofa base */}
          <polygon
            points="275,215 358,263 392,243 309,195"
            className="fill-stone-400/40 dark:fill-zinc-700/80"
          />
          <polygon
            points="275,215 358,263 358,282 275,234"
            className="fill-stone-500/40 dark:fill-zinc-800/90"
          />
          <polygon
            points="358,263 392,243 392,262 358,282"
            className="fill-stone-600/40 dark:fill-zinc-900/95"
          />
          {/* Sofa backrest */}
          <polygon
            points="309,195 392,243 392,208 309,160"
            className="fill-stone-500/45 dark:fill-zinc-700/90"
          />
        </g>

        {/* Armchair on left */}
        <g className="stroke-stone-700/70 dark:stroke-zinc-400/70" strokeWidth="1.3">
          <polygon
            points="148,255 186,277 215,260 177,238"
            className="fill-stone-400/45 dark:fill-zinc-700/80"
          />
          <polygon
            points="148,255 186,277 186,296 148,274"
            className="fill-stone-500/45 dark:fill-zinc-800/90"
          />
          <polygon
            points="148,255 148,225 177,208 177,238"
            className="fill-stone-500/50 dark:fill-zinc-700/90"
          />
        </g>

        {/* Coffee table in center */}
        <g className="stroke-stone-700/80 dark:stroke-zinc-300/75" strokeWidth="1.3">
          <polygon
            points="212,282 268,314 306,292 250,260"
            className="fill-amber-800/35 dark:fill-amber-900/50"
          />
          <polygon
            points="212,282 268,314 268,324 212,292"
            className="fill-amber-950/45 dark:fill-zinc-900/90"
          />
          <polygon
            points="268,314 306,292 306,302 268,324"
            className="fill-amber-950/55 dark:fill-zinc-950/95"
          />
        </g>

        {/* Side table + glowing lamp */}
        <g>
          <ellipse
            cx="215"
            cy="240"
            rx="16"
            ry="9"
            className="fill-stone-400/50 dark:fill-zinc-700 stroke-stone-700/70 dark:stroke-zinc-400/70"
            strokeWidth="1.2"
          />
          <circle cx="215" cy="227" r="6" fill={glowColor} fillOpacity="0.95" />
          <circle cx="215" cy="227" r="14" fill={glowColor} fillOpacity="0.25" />
        </g>

        {/* Viewfinder camera frustum indicator */}
        {isViewfinder && (
          <g stroke="#818cf8" strokeWidth="1.5" strokeDasharray="4 3">
            <line x1="95" y1="335" x2="220" y2="230" />
            <line x1="95" y1="335" x2="290" y2="280" />
            <line x1="95" y1="335" x2="180" y2="195" />
            <circle cx="95" cy="335" r="5" fill="#818cf8" />
          </g>
        )}

        {/* Splat-to-mesh wireframe facets */}
        {isSplatMesh && (
          <g stroke="#f472b6" strokeWidth="1" strokeOpacity="0.6">
            <polygon points="212,282 268,314 250,260" fill="#f472b6" fillOpacity="0.1" />
            <polygon points="268,314 306,292 250,260" fill="#f472b6" fillOpacity="0.15" />
            <polygon points="275,215 358,263 309,195" fill="#f472b6" fillOpacity="0.1" />
          </g>
        )}
      </svg>
    </div>
  );
};
