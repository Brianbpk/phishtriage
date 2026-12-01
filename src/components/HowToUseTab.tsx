import { useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Loader2,
  Play,
  ShieldCheck,
} from 'lucide-react';
import { FEATURE_DEFINITIONS, FEATURE_VERSION } from '../core/featureExtractor';
import type { AppTab } from './HeaderBar';

interface HowToUseTabProps {
  onLoadStarterDataset: () => Promise<{ ok: boolean; message: string }>;
  bootstrappingDemo: boolean;
  onNavigate: (tab: AppTab) => void;
}

export function HowToUseTab({
  onLoadStarterDataset,
  bootstrappingDemo,
  onNavigate,
}: HowToUseTabProps) {
  const [loadingStarter, setLoadingStarter] = useState(false);
  const [starterStatus, setStarterStatus] = useState<{ ok: boolean; message: string } | null>(null);

  const handleTriggerStarter = async () => {
    setLoadingStarter(true);
    setStarterStatus(null);
    try {
      const res = await onLoadStarterDataset();
      setStarterStatus(res);
    } finally {
      setLoadingStarter(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Starter Dataset Trigger & Overview */}
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 max-w-2xl">
            <h1 className="text-lg font-semibold text-slate-100">
              Analyst Workflow Guide &amp; Dataset Attribution
            </h1>
            <p className="text-xs leading-relaxed text-slate-400">
              PhishTriage performs 100% client-side lexical feature extraction, in-browser TensorFlow.js training, single-pass batched ablation explainability, and optional server-proxied Gemini explanations — without ever fetching, DNS-resolving, or visiting scanned URLs.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={loadingStarter || bootstrappingDemo}
              onClick={() => void handleTriggerStarter()}
              className="inline-flex items-center gap-2 rounded-md bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50 transition-colors whitespace-nowrap"
            >
              {loadingStarter || bootstrappingDemo ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Training Starter Model...
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" />
                  Load starter dataset
                </>
              )}
            </button>
          </div>
        </div>

        {starterStatus && (
          <div
            className={`flex items-center justify-between gap-3 rounded-md border px-4 py-2.5 text-xs ${
              starterStatus.ok
                ? 'border-emerald-500/30 bg-emerald-950/20 text-emerald-200'
                : 'border-amber-500/30 bg-amber-950/25 text-amber-200'
            }`}
          >
            <div className="flex items-center gap-2">
              {starterStatus.ok ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
              ) : (
                <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" />
              )}
              <span>{starterStatus.message}</span>
            </div>
            {starterStatus.ok ? (
              <button
                type="button"
                onClick={() => onNavigate('triage')}
                className="font-semibold text-emerald-300 underline underline-offset-2 whitespace-nowrap"
              >
                Open Scan &amp; Triage
              </button>
            ) : (
              <button
                type="button"
                onClick={() => onNavigate('train')}
                className="font-semibold text-amber-300 underline underline-offset-2 whitespace-nowrap"
              >
                Upload CSV in Train &amp; Models
              </button>
            )}
          </div>
        )}
      </section>

      {/* Step-by-step Workflow */}
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <ShieldCheck className="h-4 w-4 text-sky-400" />
            <span>01. Safe Lexical Triage Workflow</span>
          </div>
          <ol className="list-decimal list-inside space-y-2 text-xs leading-relaxed text-slate-300">
            <li>
              Paste URLs or upload a <span className="font-mono">.txt</span> / <span className="font-mono">.csv</span> in <strong>Scan &amp; Triage</strong>. Inputs are normalized, deduplicated by <span className="font-mono">normalizedUrl</span>, and capped at 5,000 rows per scan.
            </li>
            <li>
              Dangerous schemes (<span className="font-mono">javascript:</span>, <span className="font-mono">data:</span>, <span className="font-mono">vbscript:</span>, <span className="font-mono">file:</span>) and invalid/non-web strings bypass ML scoring with explicit reasons. Private/internal hosts are scored and tagged with a public-data notice.
            </li>
            <li>
              Adjust live threshold sliders to re-bucket rows instantly without re-running TensorFlow.js inference.
            </li>
            <li>
              Work through the <strong>Needs Review</strong> queue rapidly using keyboard shortcuts: <span className="font-mono text-slate-100">J</span>/<span className="font-mono text-slate-100">K</span> navigate, <span className="font-mono text-slate-100">P</span> Confirmed Phishing, <span className="font-mono text-slate-100">S</span> Confirmed Safe, <span className="font-mono text-slate-100">U</span> undo, <span className="font-mono text-slate-100">Enter</span> expand drawer.
            </li>
            <li>
              Click <strong>Add reviewed URLs to training data</strong> to fold analyst-verified verdicts into your next training run, or download hardened CSV/JSON/blocklist exports.
            </li>
          </ol>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <BookOpen className="h-4 w-4 text-sky-400" />
            <span>02. Training, Ablation &amp; Benchmarking</span>
          </div>
          <ol className="list-decimal list-inside space-y-2 text-xs leading-relaxed text-slate-300">
            <li>
              Upload any labeled CSV in <strong>Train &amp; Models</strong> (or place <span className="font-mono">phiusiil-sample-2000.csv</span> in <span className="font-mono">public/starter-data/</span>). Always verify the 5-row preview with the explicit <span className="font-mono">1 = phishing</span> vs. <span className="font-mono">1 = safe</span> radio selector.
            </li>
            <li>
              Inspect structural health warnings for class imbalance, leading <span className="font-mono">www.</span> skew, and bare-homepage shortcut bias before training. StandardScaler fits strictly on the 70% training split with zero-variance protection.
            </li>
            <li>
              Use <strong>Auto-Tune Thresholds from Validation Set</strong> to pick cutoffs targeting ~95% Phishing precision, then save thresholds onto the version-gated (<span className="font-mono">v{FEATURE_VERSION}</span>) model bundle.
            </li>
            <li>
              Run <strong>Benchmark Section A</strong> to compare {FEATURE_DEFINITIONS.length}-feature vs. {FEATURE_DEFINITIONS.length + 1}-feature (+HTTPS) vs. Logistic Regression on the same split, and <strong>Section B</strong> to compare local TF.js latency and F1 against Gemini on up to 200 untouched holdout URLs.
            </li>
          </ol>
        </div>
      </section>

      {/* Primary Lexical Features Reference */}
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-100">
            Primary Lexical Feature Pipeline ({FEATURE_DEFINITIONS.length} features · FEATURE_VERSION {FEATURE_VERSION})
          </h2>
          <span className="text-xs text-slate-400">Protocol (isHttps) excluded from primary model</span>
        </div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3 text-xs">
          {FEATURE_DEFINITIONS.map((f, idx) => (
            <div
              key={f.name}
              className="rounded-md border border-slate-800 bg-[#0B1120] px-3 py-2 space-y-0.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-sky-300">{f.name}</span>
                <span className="font-mono text-[10px] text-slate-500">
                  #{idx + 1} · {f.stage}
                </span>
              </div>
              <p className="text-[11px] leading-snug text-slate-400">{f.description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* PhiUSIIL Dataset Attribution */}
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-2">
        <h2 className="text-sm font-semibold text-slate-100">PhiUSIIL Dataset Attribution</h2>
        <p className="text-xs leading-relaxed text-slate-300">
          Starter and benchmark datasets supported by this tool reference the{' '}
          <strong>PhiUSIIL Phishing URL (Website)</strong> dataset created by{' '}
          <strong>Arvind Prasad</strong> and <strong>Shalini Chandra</strong>, published via the{' '}
          <strong>UCI Machine Learning Repository</strong> (2024, DOI:{' '}
          <span className="font-mono text-slate-200">10.24432/C55D0Q</span>, CC BY 4.0).
        </p>
        <p className="text-xs leading-relaxed text-slate-400">
          Note: In the raw UCI PhiUSIIL CSV (56 columns), <span className="font-mono text-slate-200">label = 1</span> denotes a legitimate (safe) website and <span className="font-mono text-slate-200">label = 0</span> denotes phishing. In two-column starter and retraining files (<span className="font-mono text-slate-200">phiusiil-sample-2000.csv</span>), <span className="font-mono text-slate-200">label = 1</span> denotes phishing. PhishTriage ignores all non-URL HTML/DOM columns and always requires explicit confirmation of the label mapping before training.
        </p>
      </section>
    </div>
  );
}
