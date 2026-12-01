import { Shield, AlertTriangle, CheckCircle2, WifiOff } from 'lucide-react';
import type { ModelBundle } from '../types/model';
import type { ServerHealthStatus } from '../services/geminiClient';

export type AppTab = 'triage' | 'train' | 'benchmark' | 'config' | 'howto';

interface HeaderBarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  activeModel: ModelBundle | null;
  bootstrappingDemo: boolean;
  bootstrapProgress?: string;
  apiHealth: ServerHealthStatus;
}

const NAV_TABS: Array<{ id: AppTab; label: string }> = [
  { id: 'triage', label: 'Scan & Triage' },
  { id: 'train', label: 'Train & Models' },
  { id: 'benchmark', label: 'Benchmark' },
  { id: 'config', label: 'Config' },
  { id: 'howto', label: 'How to Use' },
];

function formatDateShort(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString(undefined, {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
    });
  } catch {
    return iso.slice(0, 10);
  }
}

export function HeaderBar({
  activeTab,
  onSelectTab,
  activeModel,
  bootstrappingDemo,
  bootstrapProgress,
  apiHealth,
}: HeaderBarProps) {
  const healthBadge =
    apiHealth.status === 'ready'
      ? {
          icon: <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" aria-hidden="true" />,
          label: 'Gemini ready',
          textClass: 'text-emerald-300',
          borderClass: 'border-emerald-500/30 bg-emerald-950/30',
          title: `API healthy · Gemini configured${apiHealth.model ? ` (${apiHealth.model})` : ''}`,
        }
      : apiHealth.status === 'unconfigured'
      ? {
          icon: <AlertTriangle className="h-3.5 w-3.5 text-amber-400 shrink-0" aria-hidden="true" />,
          label: 'No Gemini key',
          textClass: 'text-amber-300',
          borderClass: 'border-amber-500/30 bg-amber-950/30',
          title: 'API server is reachable, but GEMINI_API_KEY is not configured.',
        }
      : apiHealth.status === 'unreachable'
      ? {
          icon: <WifiOff className="h-3.5 w-3.5 text-rose-400 shrink-0" aria-hidden="true" />,
          label: 'API offline',
          textClass: 'text-rose-300',
          borderClass: 'border-rose-500/30 bg-rose-950/30',
          title: apiHealth.detail || 'Explanation server not reachable (/api/health did not return JSON).',
        }
      : {
          icon: <span className="h-2 w-2 rounded-full bg-slate-500 shrink-0" aria-hidden="true" />,
          label: 'Checking API',
          textClass: 'text-slate-400',
          borderClass: 'border-slate-700/60 bg-slate-900/50',
          title: 'Checking /api/health...',
        };

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800 bg-[#0F172A]/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-4 px-6 py-3">
        {/* Zone 1: Brand wordmark */}
        <div className="flex items-center gap-2.5 whitespace-nowrap shrink-0">
          <Shield className="h-5 w-5 text-sky-400 shrink-0" aria-hidden="true" />
          <span className="text-base font-bold tracking-tight text-slate-100">
            PhishTriage
          </span>
        </div>

        {/* Zone 2: Navigation tabs in exact required order */}
        <nav aria-label="Primary navigation" className="flex items-center gap-1 overflow-x-auto">
          {NAV_TABS.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onSelectTab(tab.id)}
                className={`relative px-3.5 py-2 text-sm font-medium transition-colors whitespace-nowrap shrink-0 rounded-md focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-400 ${
                  isActive
                    ? 'text-sky-300 bg-slate-800/80'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/40'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Active model readout + /api/health indicator */}
        <div className="flex items-center gap-3 text-xs text-slate-400 whitespace-nowrap shrink-0">
          <div className="hidden xl:flex items-center gap-2.5">
            {bootstrappingDemo ? (
              <span className="font-mono text-sky-300">
                {bootstrapProgress || 'Training starter demo model...'}
              </span>
            ) : activeModel ? (
              <>
                <span className="max-w-[180px] truncate font-medium text-slate-200" title={activeModel.name}>
                  {activeModel.name}
                </span>
                {activeModel.isDemo && (
                  <span className="inline-flex items-center gap-1 text-amber-400 font-medium">
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    Demo model
                  </span>
                )}
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span>{formatDateShort(activeModel.createdAt)}</span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="font-mono tabular-nums text-slate-200">
                  F1 {(activeModel.testMetrics.f1 * 100).toFixed(1)}%
                </span>
              </>
            ) : (
              <span className="text-slate-500">No active model</span>
            )}
          </div>

          <span
            title={healthBadge.title}
            className={`hidden sm:inline-flex items-center gap-1.5 rounded border px-2 py-1 text-[11px] font-medium ${healthBadge.borderClass} ${healthBadge.textClass}`}
          >
            {healthBadge.icon}
            <span>{healthBadge.label}</span>
          </span>
        </div>
      </div>

      {/* Demo model sample-size notice bar (shown strictly when active model is a demo model) */}
      {activeModel?.isDemo && (
        <div className="border-t border-amber-500/20 bg-amber-950/30 px-6 py-1.5">
          <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-4 text-xs text-amber-200/90">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400 shrink-0" aria-hidden="true" />
              <span>
                <strong className="font-semibold text-amber-300">Demo model:</strong>{' '}
                Trained on a small sample. Train your own model on a larger dataset for real use.
              </span>
            </div>
            <button
              type="button"
              onClick={() => onSelectTab('train')}
              className="text-amber-300 underline underline-offset-2 hover:text-amber-100 whitespace-nowrap shrink-0"
            >
              Train custom model
            </button>
          </div>
        </div>
      )}
    </header>
  );
}
