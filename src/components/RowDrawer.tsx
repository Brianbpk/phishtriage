import { useState } from 'react';
import {
  AlertTriangle,
  Ban,
  Check,
  CheckCircle2,
  Copy,
  Info,
  Loader2,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  X,
} from 'lucide-react';
import type { AnalystDecision, ScanRow } from '../types/triage';
import { defangUrl } from '../core/defang';
import { LOG1P_FEATURE_NAMES } from '../core/featureExtractor';

interface RowDrawerProps {
  row: ScanRow;
  onClose: () => void;
  onSetDecision: (rowId: string, decision: AnalystDecision) => void;
  onSetNote: (rowId: string, note: string) => void;
  onRequestExplain: (row: ScanRow) => void;
  onRunAblation: (row: ScanRow) => void;
}

export const NOT_FLAGGED_TOOLTIP =
  "Low phishing score. Not a guarantee of safety: the training data's safe URLs are homepages only.";

export const OOD_NOTE =
  'Model never saw safe URLs with paths. Score may be biased toward phishing.';

export function RuleOverrideBadge({ label }: { label: string }) {
  return (
    <span className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-950/40 px-1.5 py-0.5 text-[11px] font-medium text-amber-300">
      <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function VerdictIndicator({ verdict }: { verdict: ScanRow['verdict'] }) {
  switch (verdict) {
    case 'Phishing':
      return (
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-red-400 whitespace-nowrap">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          Phishing
        </span>
      );
    case 'Needs Review':
      return (
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-400 whitespace-nowrap">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          Needs Review
        </span>
      );
    case 'Not Flagged':
      return (
        <span
          title={NOT_FLAGGED_TOOLTIP}
          className="inline-flex cursor-help items-center gap-1.5 text-xs font-semibold text-emerald-400 whitespace-nowrap"
        >
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>Not Flagged</span>
          <Info className="h-3 w-3 shrink-0 opacity-70" aria-hidden="true" />
        </span>
      );
    case 'Dangerous Scheme':
      return (
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-400 whitespace-nowrap">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          Dangerous Scheme
        </span>
      );
    case 'Invalid':
      return (
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-400 whitespace-nowrap">
          <Ban className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          Invalid
        </span>
      );
  }
}

export function RowDrawer({
  row,
  onClose,
  onSetDecision,
  onSetNote,
  onRequestExplain,
  onRunAblation,
}: RowDrawerProps) {
  const [copiedField, setCopiedField] = useState<'raw' | 'normalized' | null>(null);

  const handleCopy = async (text: string, field: 'raw' | 'normalized') => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedField(field);
      setTimeout(() => setCopiedField(null), 1500);
    } catch {
      // Clipboard unavailable in restricted context
    }
  };

  const maxAbsImpact = row.ablation
    ? Math.max(0.01, ...row.ablation.contributions.map((c) => Math.abs(c.impact)))
    : 0.01;

  const isOutOfDistribution =
    row.parsed.category === 'web' &&
    (row.parsed.isOutOfDistribution ??
      (row.parsed.pathname !== '' || row.parsed.queryParams.length > 0));

  return (
    <div className="border-t border-slate-800 bg-[#0D1526] px-6 py-5">
      {/* Header row */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="space-y-1.5 min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-3">
            <VerdictIndicator verdict={row.verdict} />
            {row.ruleOverride && <RuleOverrideBadge label={row.ruleOverride} />}
            {row.probability !== null && (
              <>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="font-mono text-xs tabular-nums text-slate-200">
                  Confidence {(row.probability * 100).toFixed(2)}%
                </span>
              </>
            )}
            {row.ruleOverride && row.modelVerdict && row.modelVerdict !== row.verdict && (
              <>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="text-xs text-slate-400">
                  Raw model bucket:{' '}
                  <span className="font-medium text-slate-200">{row.modelVerdict}</span>
                </span>
              </>
            )}
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span className="text-xs text-slate-400">
              Explicit scheme:{' '}
              <span className="font-mono text-slate-200">
                {row.parsed.category === 'web'
                  ? row.parsed.hasExplicitScheme === 1
                    ? `Yes (${row.parsed.originalScheme}://)`
                    : 'No (prepended http://)'
                  : row.parsed.originalScheme || 'none'}
              </span>
              <span className="ml-1 text-[11px] text-slate-500">(display only)</span>
            </span>
            {row.parsed.isInternal && (
              <>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="text-xs font-medium text-amber-300">
                  Internal ({row.parsed.internalReason}) — Model trained on public URLs.
                </span>
              </>
            )}
            {isOutOfDistribution && (
              <>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="text-xs font-medium text-amber-300" title={OOD_NOTE}>
                  Out of distribution — {OOD_NOTE}
                </span>
              </>
            )}
            {row.parsed.isTruncated && (
              <>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="text-xs font-medium text-amber-300">
                  Truncated to 2,048 chars for lexical extraction (original length {row.rawUrl.length.toLocaleString()})
                </span>
              </>
            )}
          </div>

          {row.parsed.category !== 'web' && row.parsed.reason && (
            <p className="text-sm text-slate-300">{row.parsed.reason}</p>
          )}
        </div>

        <button
          type="button"
          onClick={onClose}
          aria-label="Close inspection drawer"
          className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 transition-colors"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* URL Comparison & IDN/PSL Grid */}
      <div className="mt-4 grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Left: Raw vs Normalized + IDN/PSL */}
        <div className="space-y-4">
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-400">Raw Input (defanged display)</span>
              <button
                type="button"
                onClick={() => handleCopy(row.rawUrl, 'raw')}
                className="inline-flex items-center gap-1.5 text-xs text-sky-400 hover:text-sky-300 transition-colors"
              >
                {copiedField === 'raw' ? (
                  <>
                    <Check className="h-3.5 w-3.5" />
                    Copied raw
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    Copy raw URL
                  </>
                )}
              </button>
            </div>
            <div className="rounded-md border border-slate-800 bg-[#0B1120] px-3 py-2 font-mono text-xs text-slate-200 break-all">
              {defangUrl(row.rawUrl)}
            </div>
          </div>

          {row.parsed.category === 'web' && (
            <>
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-400">Normalized URL (defanged display)</span>
                  <button
                    type="button"
                    onClick={() => handleCopy(row.normalizedUrl, 'normalized')}
                    className="inline-flex items-center gap-1.5 text-xs text-sky-400 hover:text-sky-300 transition-colors"
                  >
                    {copiedField === 'normalized' ? (
                      <>
                        <Check className="h-3.5 w-3.5" />
                        Copied raw
                      </>
                    ) : (
                      <>
                        <Copy className="h-3.5 w-3.5" />
                        Copy normalized
                      </>
                    )}
                  </button>
                </div>
                <div className="rounded-md border border-slate-800 bg-[#0B1120] px-3 py-2 font-mono text-xs text-slate-300 break-all">
                  {defangUrl(row.normalizedUrl)}
                </div>
                {row.parsed.hadLeadingWww && (
                  <p className="text-xs text-slate-400">
                    Original host:{' '}
                    <span className="font-mono text-slate-200">{row.parsed.displayHostname}</span>{' '}
                    <span className="text-slate-500">
                      (leading <span className="font-mono">www.</span> stripped before feature extraction)
                    </span>
                  </p>
                )}
                {row.parsed.strippedTrackingParams.length > 0 && (
                  <p className="text-xs text-slate-400">
                    Stripped tracking params:{' '}
                    <span className="font-mono text-slate-300">
                      {row.parsed.strippedTrackingParams.join(', ')}
                    </span>
                  </p>
                )}
              </div>

              {/* PSL & IDN Inspection */}
              <div className="rounded-md border border-slate-800 bg-[#0F172A] p-3.5 space-y-2.5">
                <h4 className="text-xs font-semibold text-slate-200">
                  Public Suffix List &amp; IDN Inspection
                </h4>
                <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
                  <div>
                    <dt className="text-slate-500">Registered Domain</dt>
                    <dd className="font-mono text-slate-200 break-all">
                      {row.parsed.registeredDomain || '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Subdomain / Public Suffix</dt>
                    <dd className="font-mono text-slate-200 break-all">
                      {row.parsed.subdomain || '(none)'} / {row.parsed.publicSuffix || '(none)'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">IDN Unicode Form</dt>
                    <dd className="font-mono text-slate-200 break-all">
                      {row.parsed.unicodeHostname || '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">IDN Punycode (ASCII) Form</dt>
                    <dd className="font-mono text-slate-200 break-all">
                      {row.parsed.punycodeHostname || '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Detected Unicode Scripts</dt>
                    <dd className="text-slate-200">
                      {row.parsed.detectedScripts.length > 0
                        ? row.parsed.detectedScripts.join(', ')
                        : 'ASCII / None'}
                      {row.parsed.hasMixedScript && (
                        <span className="ml-2 font-semibold text-red-400">
                          Mixed-script homograph flag
                        </span>
                      )}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Host Classification</dt>
                    <dd className="text-slate-200">
                      {row.parsed.isIpHost
                        ? `IP Host (${row.parsed.ipType})`
                        : row.parsed.hasPunycode
                          ? 'IDN Punycode Domain'
                          : 'Standard Domain'}
                    </dd>
                  </div>
                </dl>
              </div>
            </>
          )}
        </div>

        {/* Right: Top 3 Ablation Bars + Gemini Explanation + Analyst Review */}
        <div className="space-y-4">
          {row.parsed.category === 'web' && (
            <>
              {/* Top 3 Ablation Impact Bars (Log-Odds) */}
              <div className="rounded-md border border-slate-800 bg-[#0F172A] p-3.5 space-y-3">
                <div className="space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <h4 className="text-xs font-semibold text-slate-200">
                      Top 3 Batched Ablation Drivers (Log-Odds)
                    </h4>
                    {!row.ablation && (
                      <button
                        type="button"
                        onClick={() => onRunAblation(row)}
                        className="text-xs font-medium text-sky-400 hover:text-sky-300"
                      >
                        Compute ablation
                      </button>
                    )}
                  </div>
                  <p className="text-[11px] text-slate-400">
                    Log-odds shift = <span className="font-mono text-slate-300">logit(p₀) − logit(pⱼ)</span>. Higher positive values pushed stronger toward Phishing; negative values pushed toward Safe (stays informative near 0% or 100%).
                  </p>
                </div>

                {row.ablation ? (
                  <div className="space-y-2.5">
                    {row.ablation.top3.map((feat) => {
                      const pct = Math.min(100, (Math.abs(feat.impact) / maxAbsImpact) * 100);
                      const isPhishingPush = feat.impact >= 0;
                      return (
                        <div key={feat.name} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="text-slate-200 font-medium">
                              {feat.label}{' '}
                              <span className="font-mono text-slate-400">
                                ({Number.isInteger(feat.value) ? feat.value : feat.value.toFixed(3)})
                              </span>
                            </span>
                            <span
                              className={`font-mono tabular-nums font-medium ${
                                isPhishingPush ? 'text-red-400' : 'text-emerald-400'
                              }`}
                            >
                              {isPhishingPush ? '+' : ''}
                              {feat.impact.toFixed(2)} log-odds{' '}
                              <span className="text-[11px] font-normal text-slate-500">
                                {isPhishingPush ? 'toward Phishing' : 'toward Safe'}
                              </span>
                            </span>
                          </div>
                          <div className="h-2 w-full overflow-hidden rounded-sm bg-slate-800">
                            <div
                              className={`h-full rounded-sm ${
                                isPhishingPush ? 'bg-red-500/80' : 'bg-emerald-500/80'
                              }`}
                              style={{ width: `${Math.max(4, pct)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="text-xs text-slate-400">
                    Ablation is computed automatically for Phishing and Needs Review rows, or on demand when a Not Flagged row is inspected.
                  </p>
                )}
              </div>

              {/* Gemini Explanation (plain text node only) */}
              <div className="rounded-md border border-slate-800 bg-[#0F172A] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                    <Sparkles className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
                    <span>Gemini Lexical Explanation</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => onRequestExplain(row)}
                    disabled={row.explanationStatus === 'pending'}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50 transition-colors"
                  >
                    {row.explanationStatus === 'pending' ? (
                      <>
                        <Loader2 className="h-3 w-3 animate-spin" />
                        Explaining...
                      </>
                    ) : row.explanation ? (
                      'Refresh'
                    ) : (
                      'Explain'
                    )}
                  </button>
                </div>

                {row.explanationStatus === 'pending' ? (
                  <p className="text-xs text-sky-300">Explanation pending...</p>
                ) : row.explanation ? (
                  /* Strictly rendered as React text node — never dangerouslySetInnerHTML */
                  <p className="text-sm leading-relaxed text-slate-200">{row.explanation}</p>
                ) : row.explanationStatus === 'unavailable' || row.explanationStatus === 'error' ? (
                  <p className="text-xs text-slate-400">
                    {row.explanationError?.startsWith('Explanation server not reachable')
                      ? `${row.explanationError}.`
                      : `Gemini unavailable${row.explanationError ? ` (${row.explanationError})` : ''}.`}{' '}
                    Local model verdicts and ablation remain fully operational.
                  </p>
                ) : (
                  <p className="text-xs text-slate-400">
                    Click Explain to request a concise 1–2 sentence explanation grounded strictly in this row&apos;s ablation features.
                  </p>
                )}
              </div>
            </>
          )}

          {/* Analyst Decision & Note */}
          <div className="rounded-md border border-slate-800 bg-[#0F172A] p-3.5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h4 className="text-xs font-semibold text-slate-200">
                Analyst Decision (preserves model verdict)
              </h4>
              <span className="text-[11px] text-slate-500 font-mono">
                Shortcuts: P phishing · S safe · U undo
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => onSetDecision(row.id, 'confirmed_phishing')}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                  row.review.decision === 'confirmed_phishing'
                    ? 'bg-red-600 text-white'
                    : 'border border-slate-700 bg-slate-800 text-slate-300 hover:border-red-500/60 hover:text-red-300'
                }`}
              >
                <ShieldAlert className="h-3.5 w-3.5" />
                Confirmed Phishing
              </button>
              <button
                type="button"
                onClick={() => onSetDecision(row.id, 'confirmed_safe')}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                  row.review.decision === 'confirmed_safe'
                    ? 'bg-emerald-600 text-white'
                    : 'border border-slate-700 bg-slate-800 text-slate-300 hover:border-emerald-500/60 hover:text-emerald-300'
                }`}
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                Confirmed Safe
              </button>
              {row.review.decision !== null && (
                <button
                  type="button"
                  onClick={() => onSetDecision(row.id, null)}
                  className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Undo
                </button>
              )}
            </div>
            <div>
              <label htmlFor={`note-${row.id}`} className="sr-only">
                Analyst Note
              </label>
              <textarea
                id={`note-${row.id}`}
                rows={2}
                value={row.review.note}
                onChange={(e) => onSetNote(row.id, e.target.value)}
                placeholder="Optional analyst triage note (exported in CSV/JSON)..."
                className="w-full rounded-md border border-slate-800 bg-[#0B1120] px-3 py-2 text-xs text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
              />
            </div>
          </div>
        </div>
      </div>

      {/* Full Feature Vector & Ablation Table */}
      {row.parsed.category === 'web' && row.ablation && (
        <div className="mt-5">
          <div className="mb-2 flex items-center justify-between">
            <h4 className="text-xs font-semibold text-slate-300">
              Full Lexical Feature Vector ({row.ablation.contributions.length} features)
            </h4>
            <span className="inline-flex items-center gap-1 text-[11px] text-slate-500">
              <Info className="h-3 w-3" aria-hidden="true" />
              Log-odds impact = logit(p₀) − logit(pⱼ) with p clamped to [1e−6, 1 − 1e−6]
            </span>
          </div>
          <div className="overflow-x-auto rounded-md border border-slate-800">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0F172A] text-slate-400">
                  <th className="px-3 py-2 font-medium">Feature</th>
                  <th className="px-3 py-2 font-medium">Key</th>
                  <th className="px-3 py-2 text-right font-medium">Raw Value</th>
                  <th className="px-3 py-2 text-right font-medium">Standardized (z)</th>
                  <th className="px-3 py-2 text-right font-medium">Ablation Impact (log-odds)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 bg-[#0B1120]">
                {[...row.ablation.contributions]
                  .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
                  .map((c) => (
                    <tr key={c.name} className="hover:bg-slate-900/60">
                      <td className="px-3 py-1.5 text-slate-200">{c.label}</td>
                      <td className="px-3 py-1.5 font-mono text-slate-400">
                        {c.name}
                        {LOG1P_FEATURE_NAMES.has(c.name) && (
                          <span className="ml-1.5 text-[10px] text-slate-500">(log1p)</span>
                        )}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono tabular-nums text-slate-200">
                        {Number.isInteger(c.value) ? c.value : c.value.toFixed(4)}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono tabular-nums text-slate-400">
                        {c.standardizedValue >= 0 ? '+' : ''}
                        {c.standardizedValue.toFixed(2)}
                      </td>
                      <td
                        className={`px-3 py-1.5 text-right font-mono tabular-nums font-medium ${
                          c.impact > 0.05
                            ? 'text-red-400'
                            : c.impact < -0.05
                              ? 'text-emerald-400'
                              : 'text-slate-500'
                        }`}
                      >
                        {c.impact >= 0 ? '+' : ''}
                        {c.impact.toFixed(2)}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
