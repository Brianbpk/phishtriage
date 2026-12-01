import { useCallback, useEffect, useState } from 'react';
import type { FeatureConfig } from './types/features';
import type { ModelBundle, ThresholdConfig } from './types/model';
import type { ReviewedTrainingRecord } from './types/triage';
import { DEFAULT_FEATURE_CONFIG, FEATURE_VERSION } from './core/featureExtractor';
import {
  DEFAULT_THRESHOLDS,
  getActiveModelId,
  getAllModels,
  getReviewedTrainingPool,
  getStoredDefaultThresholds,
  getStoredFeatureConfig,
  saveDefaultThresholds,
  saveFeatureConfig,
  saveModel,
  setActiveModelId,
} from './storage/db';
import {
  applyLabelMapping,
  fetchStarterDatasetCsv,
  parseTrainingCsv,
} from './ml/csvDataset';
import { fetchStarterModelBundle } from './ml/modelBundle';
import { startTrainingInWorker } from './ml/workerRunner';
import { checkServerHealth, type ServerHealthStatus } from './services/geminiClient';
import { HeaderBar, type AppTab } from './components/HeaderBar';
import { TriageTab } from './components/TriageTab';
import { TrainTab } from './components/TrainTab';
import { BenchmarkTab } from './components/BenchmarkTab';
import { ConfigTab } from './components/ConfigTab';
import { HowToUseTab } from './components/HowToUseTab';

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('triage');
  const [models, setModels] = useState<ModelBundle[]>([]);
  const [activeModelIdState, setActiveModelIdState] = useState<string | null>(null);
  const [featureConfig, setFeatureConfig] = useState<FeatureConfig>(DEFAULT_FEATURE_CONFIG);
  const [defaultThresholds, setDefaultThresholds] = useState<ThresholdConfig>(DEFAULT_THRESHOLDS);
  const [reviewedPool, setReviewedPool] = useState<ReviewedTrainingRecord[]>([]);

  const [initialized, setInitialized] = useState(false);
  const [bootstrappingDemo, setBootstrappingDemo] = useState(false);
  const [bootstrapProgress, setBootstrapProgress] = useState<string>('');
  const [apiHealth, setApiHealth] = useState<ServerHealthStatus>({
    status: 'checking',
    ok: false,
    geminiConfigured: false,
  });

  const refreshModels = useCallback(async () => {
    const [all, storedActiveId] = await Promise.all([getAllModels(), getActiveModelId()]);
    setModels(all);
    const compatible = all.filter((m) => m.featureVersion === FEATURE_VERSION);
    if (storedActiveId && compatible.some((m) => m.id === storedActiveId)) {
      setActiveModelIdState(storedActiveId);
    } else if (compatible.length > 0) {
      setActiveModelIdState(compatible[0].id);
      await setActiveModelId(compatible[0].id);
    } else {
      setActiveModelIdState(null);
      await setActiveModelId(null);
    }
    return compatible;
  }, []);

  const refreshReviewedPool = useCallback(async () => {
    const pool = await getReviewedTrainingPool();
    setReviewedPool(pool);
  }, []);

  const trainFromStarterCsv = useCallback(
    async (
      cfg: FeatureConfig,
      thresholds: ThresholdConfig
    ): Promise<{ ok: boolean; message: string }> => {
      const csvText = await fetchStarterDatasetCsv();
      if (!csvText) {
        return {
          ok: false,
          message:
            'Starter dataset /starter-data/phiusiil-sample-2000.csv was not found. Place it in public/starter-data/ or upload any labeled CSV in Train & Models.',
        };
      }

      setBootstrappingDemo(true);
      setBootstrapProgress('Parsing starter dataset...');

      try {
        const parsed = await parseTrainingCsv(csvText, 'phiusiil-sample-2000.csv');
        const mapped = applyLabelMapping(parsed.rows, 'one_is_phishing');

        if (mapped.length < 30) {
          return {
            ok: false,
            message: 'Starter dataset has fewer than 30 valid labeled rows.',
          };
        }

        const handle = startTrainingInWorker(
          {
            jobId: `starter_${Date.now()}`,
            modelName: 'Starter Lexical MLP (Demo)',
            sourceName: 'phiusiil-sample-2000.csv',
            rows: mapped,
            featureConfig: cfg,
            thresholds,
            seed: 42,
            maxEpochs: 25,
            batchSize: 64,
            patience: 5,
            includeProtocol: false,
            architecture: 'mlp',
            isDemo: true,
          },
          {
            onProgress: (ep) => {
              setBootstrapProgress(
                `Training demo model: epoch ${ep.epoch}/${ep.maxEpochs} (val_loss ${ep.valLoss.toFixed(3)})`
              );
            },
          }
        );

        const result = await handle.promise;
        await saveModel(result.bundle);
        await setActiveModelId(result.bundle.id);
        await refreshModels();

        return {
          ok: true,
          message: `Starter demo model trained live on ${result.bundle.datasetSummary.totalRows.toLocaleString()} URLs (Holdout Test F1 ${(result.bundle.testMetrics.f1 * 100).toFixed(1)}%).`,
        };
      } catch (err) {
        return {
          ok: false,
          message: `Failed to train starter model: ${err instanceof Error ? err.message : String(err)}`,
        };
      } finally {
        setBootstrappingDemo(false);
        setBootstrapProgress('');
      }
    },
    [refreshModels]
  );

  // Initial load from IndexedDB + first-launch starter model import (fallback to starter CSV demo training)
  useEffect(() => {
    let cancelled = false;
    async function boot() {
      const [storedCfg, storedThresh, allSavedModels, compatibleModels, pool] = await Promise.all([
        getStoredFeatureConfig(),
        getStoredDefaultThresholds(),
        getAllModels(),
        refreshModels(),
        getReviewedTrainingPool(),
      ]);

      if (cancelled) return;
      setFeatureConfig(storedCfg);
      setDefaultThresholds(storedThresh);
      setReviewedPool(pool);

      if (allSavedModels.length === 0 || compatibleModels.length === 0) {
        // First launch: import /starter-model/primary-15k-v4.json through normal version-gated validation
        const imported = await fetchStarterModelBundle();
        if (cancelled) return;

        if (imported.ok) {
          const starterBundle: ModelBundle = {
            ...imported.bundle,
            isDemo: false,
          };
          await saveModel(starterBundle);
          await setActiveModelId(starterBundle.id);
          await refreshModels();
          if (!cancelled) {
            setInitialized(true);
          }
          return;
        }

        // Fallback if starter bundle is missing or fails version validation: train demo model from starter CSV
        setInitialized(true);
        await trainFromStarterCsv(storedCfg, storedThresh);
        return;
      }

      setInitialized(true);
    }
    void boot();
    return () => {
      cancelled = true;
    };
  }, [refreshModels, trainFromStarterCsv]);

  // Check Express /api/health endpoint on mount
  useEffect(() => {
    let cancelled = false;
    void checkServerHealth().then((health) => {
      if (!cancelled) {
        setApiHealth(health);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const activeModel =
    models.find((m) => m.id === activeModelIdState && m.featureVersion === FEATURE_VERSION) ?? null;

  const handleModelTrained = async (bundle: ModelBundle) => {
    await saveModel(bundle);
    await setActiveModelId(bundle.id);
    await refreshModels();
  };

  const handleSelectActiveModel = async (id: string) => {
    const target = models.find((m) => m.id === id);
    if (!target || target.featureVersion !== FEATURE_VERSION) return;
    await setActiveModelId(id);
    setActiveModelIdState(id);
  };

  const handleSaveConfig = async (cfg: FeatureConfig, thresh: ThresholdConfig) => {
    await Promise.all([saveFeatureConfig(cfg), saveDefaultThresholds(thresh)]);
    setFeatureConfig(cfg);
    setDefaultThresholds(thresh);
  };

  return (
    <div className="min-h-screen bg-[#0B1120] text-slate-100 flex flex-col">
      <HeaderBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        activeModel={activeModel}
        bootstrappingDemo={bootstrappingDemo}
        bootstrapProgress={bootstrapProgress}
        apiHealth={apiHealth}
      />

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-6 py-6">
        {!initialized ? (
          <div className="py-16 text-center text-xs font-mono text-slate-400">
            Loading local model registry...
          </div>
        ) : (
          <>
            {activeTab === 'triage' && (
              <TriageTab
                activeModel={activeModel}
                featureConfig={featureConfig}
                defaultThresholds={defaultThresholds}
                bootstrappingDemo={bootstrappingDemo}
                onNavigate={setActiveTab}
                onReviewedPoolUpdated={() => void refreshReviewedPool()}
              />
            )}

            {activeTab === 'train' && (
              <TrainTab
                models={models}
                activeModel={activeModel}
                featureConfig={featureConfig}
                defaultThresholds={defaultThresholds}
                reviewedPool={reviewedPool}
                onModelTrained={handleModelTrained}
                onSelectActiveModel={handleSelectActiveModel}
                onModelsChanged={async () => {
                  await refreshModels();
                }}
                onReviewedPoolUpdated={refreshReviewedPool}
              />
            )}

            {activeTab === 'benchmark' && (
              <BenchmarkTab
                activeModel={activeModel}
                featureConfig={featureConfig}
                defaultThresholds={defaultThresholds}
              />
            )}

            {activeTab === 'config' && (
              <ConfigTab
                featureConfig={featureConfig}
                defaultThresholds={defaultThresholds}
                onSaveConfig={handleSaveConfig}
              />
            )}

            {activeTab === 'howto' && (
              <HowToUseTab
                onLoadStarterDataset={() =>
                  trainFromStarterCsv(featureConfig, defaultThresholds)
                }
                bootstrappingDemo={bootstrappingDemo}
                onNavigate={setActiveTab}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
}
