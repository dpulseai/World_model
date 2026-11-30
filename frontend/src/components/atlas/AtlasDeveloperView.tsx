import React, { useState } from 'react';
import { Copy, Check, Play, Terminal } from 'lucide-react';
import { API_BASE, listWorldSessions } from '../../api/worldsApi';

const ENDPOINTS = [
  {
    method: 'GET',
    path: '/api/worlds',
    desc: 'List all saved 3D World sessions & available style presets',
    curl: `curl -s ${API_BASE || 'http://127.0.0.1:8000'}/api/worlds`,
  },
  {
    method: 'POST',
    path: '/api/worlds/generate',
    desc: 'Generate a 3D World from 2D Plan, Image, 360° Panorama, Video, or Text',
    curl: `curl -X POST ${API_BASE || 'http://127.0.0.1:8000'}/api/worlds/generate \\
  -F "mode=plan_2d_prompt" \\
  -F "style_preset=modern_luxury" \\
  -F "prompt=Modern Luxury 2BHK Apartment"`,
  },
  {
    method: 'POST',
    path: '/api/worlds/{session_id}/edit',
    desc: 'Edit furniture pose, verify Shapely constraints (422 on collision), & re-render',
    curl: `curl -X POST ${API_BASE || 'http://127.0.0.1:8000'}/api/worlds/apartment_demo_default/edit \\
  -H "Content-Type: application/json" \\
  -d '{"item_category":"sofa","dx":0.35,"dz":0.0,"dyaw_deg":0.0}'`,
  },
  {
    method: 'POST',
    path: '/api/worlds/{session_id}/render_photoreal',
    desc: 'Trigger ControlNet-Depth + SDXL-Turbo LoRA photorealistic relighting on MI300X',
    curl: `curl -X POST ${API_BASE || 'http://127.0.0.1:8000'}/api/worlds/apartment_demo_default/render_photoreal \\
  -F "prompt=Warm golden hour interior lighting"`,
  },
  {
    method: 'GET',
    path: '/api/worlds/{session_id}/export_glb',
    desc: 'Download textured 3D proxy mesh (.glb) with projective UV atlas',
    curl: `curl -L -o world_proxy.glb ${API_BASE || 'http://127.0.0.1:8000'}/api/worlds/apartment_demo_default/export_glb`,
  },
];

export const AtlasDeveloperView: React.FC = () => {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [copied, setCopied] = useState(false);
  const [liveOutput, setLiveOutput] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);

  const active = ENDPOINTS[selectedIdx];

  const handleCopy = () => {
    navigator.clipboard.writeText(active.curl);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const handleTestList = async () => {
    setTesting(true);
    try {
      const data = await listWorldSessions();
      setLiveOutput(JSON.stringify(data, null, 2));
    } catch (err) {
      setLiveOutput(String(err));
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto px-6 py-6 lg:px-8 flex flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-atlas-text">Developer API</h1>
          <p className="text-xs text-atlas-muted mt-0.5">
            Integrate Atlas World Engine endpoints directly into your pipeline or agentic tools.
          </p>
        </div>
        <button
          onClick={handleTestList}
          disabled={testing}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-50"
        >
          <Play className="w-3.5 h-3.5" />
          {testing ? 'Calling GET /api/worlds...' : 'Test GET /api/worlds'}
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Endpoints List */}
        <div className="lg:col-span-5 flex flex-col gap-2">
          {ENDPOINTS.map((ep, idx) => (
            <button
              key={ep.path}
              onClick={() => setSelectedIdx(idx)}
              className={`p-3.5 rounded-2xl border text-left transition-all ${
                idx === selectedIdx
                  ? 'bg-atlas-surfaceHover border-indigo-500/50'
                  : 'bg-atlas-surface border-atlas-border hover:border-atlas-borderStrong'
              }`}
            >
              <div className="flex items-center gap-2">
                <span
                  className={`px-2 py-0.5 rounded-md text-[10px] font-mono font-bold ${
                    ep.method === 'GET'
                      ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'
                      : 'bg-amber-500/15 text-amber-600 dark:text-amber-400'
                  }`}
                >
                  {ep.method}
                </span>
                <span className="text-xs font-mono font-medium text-atlas-text truncate">
                  {ep.path}
                </span>
              </div>
              <p className="text-xs text-atlas-muted mt-1.5">{ep.desc}</p>
            </button>
          ))}
        </div>

        {/* Code Snippet + Live Response */}
        <div className="lg:col-span-7 flex flex-col gap-4">
          <div className="rounded-2xl border border-atlas-border bg-atlas-surface overflow-hidden">
            <div className="px-4 py-2.5 border-b border-atlas-border flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-medium text-atlas-text">
                <Terminal className="w-3.5 h-3.5 text-indigo-400" />
                <span>cURL Example</span>
              </div>
              <button
                onClick={handleCopy}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] bg-atlas-card border border-atlas-border text-atlas-muted hover:text-atlas-text"
              >
                {copied ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
            </div>
            <pre className="p-4 text-xs font-mono text-atlas-text overflow-x-auto leading-relaxed">
              {active.curl}
            </pre>
          </div>

          {liveOutput && (
            <div className="rounded-2xl border border-atlas-border bg-atlas-surface overflow-hidden">
              <div className="px-4 py-2.5 border-b border-atlas-border text-xs font-medium text-atlas-text">
                Live Response (GET /api/worlds)
              </div>
              <pre className="p-4 text-[11px] font-mono text-atlas-muted max-h-[280px] overflow-auto">
                {liveOutput}
              </pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
