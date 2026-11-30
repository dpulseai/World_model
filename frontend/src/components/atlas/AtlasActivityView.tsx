import React from 'react';
import { CheckCircle2, AlertTriangle, Clock, Cpu, Server } from 'lucide-react';
import { useAtlasStore } from '../../store/useAtlasStore';
import { ToolIcon } from './AtlasSidebar';

export const AtlasActivityView: React.FC = () => {
  const { activityLog, apiOnline, gpuOnline } = useAtlasStore();

  return (
    <div className="flex-1 overflow-y-auto px-6 py-6 lg:px-8 flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold text-atlas-text">Activity</h1>
        <p className="text-xs text-atlas-muted mt-0.5">
          Real-time backend diagnostics, MI300X GPU status, and Shapely verification events.
        </p>
      </div>

      {/* System Status Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="rounded-2xl p-4 border border-atlas-border bg-atlas-surface flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-teal-500/15 border border-teal-500/30 flex items-center justify-center">
              <Server className="w-5 h-5 text-teal-500" />
            </div>
            <div>
              <div className="text-sm font-semibold text-atlas-text">FastAPI Gateway</div>
              <div className="text-xs text-atlas-muted">http://127.0.0.1:8000</div>
            </div>
          </div>
          <span
            className={`px-2.5 py-1 rounded-full text-xs font-medium ${
              apiOnline
                ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'
                : 'bg-rose-500/15 text-rose-600 dark:text-rose-400'
            }`}
          >
            {apiOnline ? 'Connected' : 'Offline'}
          </span>
        </div>

        <div className="rounded-2xl p-4 border border-atlas-border bg-atlas-surface flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-amber-500/15 border border-amber-500/30 flex items-center justify-center">
              <Cpu className="w-5 h-5 text-amber-500" />
            </div>
            <div>
              <div className="text-sm font-semibold text-atlas-text">AMD Instinct MI300X</div>
              <div className="text-xs text-atlas-muted">
                ControlNet-Depth + SDXL-Turbo LoRA (:30000)
              </div>
            </div>
          </div>
          <span
            className={`px-2.5 py-1 rounded-full text-xs font-medium ${
              gpuOnline
                ? 'bg-amber-500/15 text-amber-600 dark:text-amber-400'
                : 'bg-atlas-card text-atlas-muted border border-atlas-border'
            }`}
          >
            {gpuOnline ? 'Online' : 'CPU PBR Fallback'}
          </span>
        </div>
      </div>

      {/* Event Feed */}
      <div className="rounded-2xl border border-atlas-border bg-atlas-surface overflow-hidden">
        <div className="px-4 py-3 border-b border-atlas-border text-xs font-semibold text-atlas-text">
          Recent Events
        </div>
        <div className="divide-y divide-atlas-border">
          {activityLog.map((item) => (
            <div key={item.id} className="px-4 py-3 flex items-center justify-between gap-4">
              <div className="flex items-center gap-3 min-w-0">
                <ToolIcon tool={item.tool} className="w-4 h-4 shrink-0" />
                <div className="min-w-0">
                  <div className="text-xs font-medium text-atlas-text truncate">{item.action}</div>
                  <div className="text-[11px] text-atlas-muted truncate">{item.detail}</div>
                </div>
              </div>
              <div className="flex items-center gap-2.5 shrink-0">
                <span className="text-[11px] text-atlas-subtle font-mono">{item.timestamp}</span>
                {item.status === 'success' ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-500" />
                ) : item.status === 'error' ? (
                  <AlertTriangle className="w-4 h-4 text-rose-500" />
                ) : (
                  <Clock className="w-4 h-4 text-amber-500" />
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
