import { useEffect, useState } from 'react';
import { CheckCircle2, Info, RotateCcw, Save } from 'lucide-react';
import type { FeatureConfig } from '../types/features';
import type { ThresholdConfig } from '../types/model';
import { DEFAULT_FEATURE_CONFIG } from '../core/featureExtractor';
import { DEFAULT_THRESHOLDS } from '../storage/db';
import { NOT_FLAGGED_TOOLTIP } from './RowDrawer';

interface ConfigTabProps {
  featureConfig: FeatureConfig;
  defaultThresholds: ThresholdConfig;
  onSaveConfig: (config: FeatureConfig, thresholds: ThresholdConfig) => Promise<void>;
}

function parseListText(text: string): string[] {
  return [
    ...new Set(
      text
        .split(/[\n,]+/)
        .map((item) => item.trim().toLowerCase())
        .filter(Boolean)
    ),
  ];
}

export function ConfigTab({
  featureConfig,
  defaultThresholds,
  onSaveConfig,
}: ConfigTabProps) {
  const [tldsText, setTldsText] = useState(featureConfig.suspiciousTlds.join(', '));
  const [brandsText, setBrandsText] = useState(featureConfig.brandTargets.join(', '));
  const [shortenersText, setShortenersText] = useState(featureConfig.urlShorteners.join(', '));
  const [keywordsText, setKeywordsText] = useState(featureConfig.suspiciousKeywords.join(', '));
  const [safeMax, setSafeMax] = useState(defaultThresholds.safeMax);
  const [phishingMin, setPhishingMin] = useState(defaultThresholds.phishingMin);
  const [brandRuleOverride, setBrandRuleOverride] = useState(
    featureConfig.brandImpersonationRuleOverride ?? true
  );
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  useEffect(() => {
    setTldsText(featureConfig.suspiciousTlds.join(', '));
    setBrandsText(featureConfig.brandTargets.join(', '));
    setShortenersText(featureConfig.urlShorteners.join(', '));
    setKeywordsText(featureConfig.suspiciousKeywords.join(', '));
    setBrandRuleOverride(featureConfig.brandImpersonationRuleOverride ?? true);
  }, [featureConfig]);

  useEffect(() => {
    setSafeMax(defaultThresholds.safeMax);
    setPhishingMin(defaultThresholds.phishingMin);
  }, [defaultThresholds]);

  const handleSave = async () => {
    const clampedSafe = Math.max(0.05, Math.min(safeMax, phishingMin - 0.05));
    const clampedPhish = Math.min(0.98, Math.max(phishingMin, clampedSafe + 0.05));

    const nextConfig: FeatureConfig = {
      suspiciousTlds: parseListText(tldsText),
      brandTargets: parseListText(brandsText),
      urlShorteners: parseListText(shortenersText),
      suspiciousKeywords: parseListText(keywordsText),
      brandImpersonationRuleOverride: brandRuleOverride,
    };
    const nextThresholds: ThresholdConfig = {
      safeMax: Number(clampedSafe.toFixed(2)),
      phishingMin: Number(clampedPhish.toFixed(2)),
    };

    await onSaveConfig(nextConfig, nextThresholds);
    setSavedNotice(
      'Configuration saved to IndexedDB. Newly trained models will embed this feature configuration automatically.'
    );
    setTimeout(() => setSavedNotice(null), 4000);
  };

  const handleResetDefaults = async () => {
    setTldsText(DEFAULT_FEATURE_CONFIG.suspiciousTlds.join(', '));
    setBrandsText(DEFAULT_FEATURE_CONFIG.brandTargets.join(', '));
    setShortenersText(DEFAULT_FEATURE_CONFIG.urlShorteners.join(', '));
    setKeywordsText(DEFAULT_FEATURE_CONFIG.suspiciousKeywords.join(', '));
    setBrandRuleOverride(DEFAULT_FEATURE_CONFIG.brandImpersonationRuleOverride);
    setSafeMax(DEFAULT_THRESHOLDS.safeMax);
    setPhishingMin(DEFAULT_THRESHOLDS.phishingMin);
    await onSaveConfig({ ...DEFAULT_FEATURE_CONFIG }, { ...DEFAULT_THRESHOLDS });
    setSavedNotice('Restored default lexical lists, rule overrides, and triage thresholds.');
    setTimeout(() => setSavedNotice(null), 4000);
  };

  return (
    <div className="space-y-6">
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-lg font-semibold text-slate-100">
              Lexical Feature &amp; Triage Configuration
            </h1>
            <p className="text-xs text-slate-400">
              Customize suspicious TLDs, brand impersonation targets, URL shorteners, keywords, and default triage thresholds. Comma- or newline-separated.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void handleResetDefaults()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700 transition-colors"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Defaults
            </button>
            <button
              type="button"
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 rounded-md bg-sky-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 transition-colors"
            >
              <Save className="h-3.5 w-3.5" />
              Save Configuration
            </button>
          </div>
        </div>

        {savedNotice && (
          <div className="flex items-center gap-2 rounded-md border border-emerald-500/30 bg-emerald-950/20 px-4 py-2.5 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
            <span>{savedNotice}</span>
          </div>
        )}

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <label className="space-y-1.5 block">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-200">Suspicious TLDs (public suffix)</span>
              <span className="font-mono text-slate-500 tabular-nums">
                {parseListText(tldsText).length} entries
              </span>
            </div>
            <textarea
              rows={5}
              value={tldsText}
              onChange={(e) => setTldsText(e.target.value)}
              className="w-full rounded-md border border-slate-800 bg-[#0B1120] p-3 font-mono text-xs leading-relaxed text-slate-200 focus:border-sky-500 focus:outline-none"
            />
          </label>

          <label className="space-y-1.5 block">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-200">
                Brand Impersonation Targets
              </span>
              <span className="font-mono text-slate-500 tabular-nums">
                {parseListText(brandsText).length} entries
              </span>
            </div>
            <textarea
              rows={5}
              value={brandsText}
              onChange={(e) => setBrandsText(e.target.value)}
              className="w-full rounded-md border border-slate-800 bg-[#0B1120] p-3 font-mono text-xs leading-relaxed text-slate-200 focus:border-sky-500 focus:outline-none"
            />
            <p className="text-[11px] text-slate-500">
              Homoglyph normalization (0→o, 1→l, rn→m, vv→w) applies to all brands. Levenshtein distance 1–2 applies only to brands with 5+ characters. Exact brand domains always score 0.
            </p>
          </label>

          <label className="space-y-1.5 block">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-200">URL Shortener Domains</span>
              <span className="font-mono text-slate-500 tabular-nums">
                {parseListText(shortenersText).length} entries
              </span>
            </div>
            <textarea
              rows={4}
              value={shortenersText}
              onChange={(e) => setShortenersText(e.target.value)}
              className="w-full rounded-md border border-slate-800 bg-[#0B1120] p-3 font-mono text-xs leading-relaxed text-slate-200 focus:border-sky-500 focus:outline-none"
            />
          </label>

          <label className="space-y-1.5 block">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-200">Suspicious Lexical Keywords</span>
              <span className="font-mono text-slate-500 tabular-nums">
                {parseListText(keywordsText).length} entries
              </span>
            </div>
            <textarea
              rows={4}
              value={keywordsText}
              onChange={(e) => setKeywordsText(e.target.value)}
              className="w-full rounded-md border border-slate-800 bg-[#0B1120] p-3 font-mono text-xs leading-relaxed text-slate-200 focus:border-sky-500 focus:outline-none"
            />
          </label>
        </div>

        {/* Rule-Based Overrides */}
        <div className="border-t border-slate-800 pt-5 space-y-2.5">
          <h2 className="text-sm font-semibold text-slate-200">Rule-Based Overrides</h2>
          <label className="flex items-start gap-3 rounded-md border border-slate-800 bg-[#0B1120] p-3.5 cursor-pointer max-w-2xl">
            <input
              type="checkbox"
              checked={brandRuleOverride}
              onChange={(e) => setBrandRuleOverride(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-slate-600 bg-slate-900 text-sky-500 focus:ring-sky-500"
            />
            <div className="space-y-1">
              <div className="text-xs font-semibold text-slate-100">
                Brand impersonation rule overrides model
              </div>
              <p className="text-[11px] leading-relaxed text-slate-400">
                When enabled, any URL with <span className="font-mono text-slate-300">isBrandLookalike = 1</span> or{' '}
                <span className="font-mono text-slate-300">brandInSubdomainOrPath = 1</span> is displayed in the{' '}
                <strong className="text-red-400">Phishing</strong> bucket with a separate{' '}
                <span className="font-mono text-amber-300">Rule: brand impersonation</span> badge naming the matched brand. The neural network&apos;s raw score and <span className="font-mono text-slate-300">modelVerdict</span> remain unchanged.
              </p>
            </div>
          </label>
        </div>

        {/* Default Triage Thresholds */}
        <div className="border-t border-slate-800 pt-5 space-y-3">
          <h2 className="text-sm font-semibold text-slate-200">Default Triage Thresholds</h2>
          <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 max-w-2xl">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span
                  title={NOT_FLAGGED_TOOLTIP}
                  className="inline-flex cursor-help items-center gap-1 text-emerald-400 font-medium"
                >
                  Not Flagged below
                  <Info className="h-3 w-3 opacity-70" aria-hidden="true" />
                </span>
                <span className="font-mono tabular-nums text-slate-100">{safeMax.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.85}
                step={0.01}
                value={safeMax}
                onChange={(e) => setSafeMax(Number(e.target.value))}
                className="triage-slider w-full"
                aria-label="Not Flagged maximum probability threshold"
              />
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-red-400 font-medium">Phishing above</span>
                <span className="font-mono tabular-nums text-slate-100">
                  {phishingMin.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.98}
                step={0.01}
                value={phishingMin}
                onChange={(e) => setPhishingMin(Number(e.target.value))}
                className="triage-slider w-full"
                aria-label="Phishing minimum probability threshold"
              />
            </div>
          </div>
          <p className="text-xs font-mono text-slate-400 tabular-nums">
            <span className="cursor-help text-emerald-400" title={NOT_FLAGGED_TOOLTIP}>
              Not Flagged &lt; {safeMax.toFixed(2)}
            </span>{' '}
            · Needs Review {safeMax.toFixed(2)}–{phishingMin.toFixed(2)} · Phishing &gt; {phishingMin.toFixed(2)}
          </p>
        </div>
      </section>
    </div>
  );
}
