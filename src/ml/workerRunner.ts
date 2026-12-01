import type { EpochLog, ModelBundle } from '../types/model';
import type {
  TrainWorkerOutgoing,
  TrainWorkerRequest,
} from './train.worker';

export interface ActiveTrainingHandle {
  stop: () => void;
  terminate: () => void;
  promise: Promise<{
    bundle: ModelBundle;
    stoppedEarly: boolean;
    trainingTimeMs: number;
  }>;
}

export function startTrainingInWorker(
  request: TrainWorkerRequest,
  callbacks?: {
    onLog?: (message: string) => void;
    onProgress?: (epochLog: EpochLog) => void;
  }
): ActiveTrainingHandle {
  const worker = new Worker(new URL('./train.worker.ts', import.meta.url), {
    type: 'module',
  });

  let settled = false;

  const promise = new Promise<{
    bundle: ModelBundle;
    stoppedEarly: boolean;
    trainingTimeMs: number;
  }>((resolve, reject) => {
    worker.onmessage = (event: MessageEvent<TrainWorkerOutgoing>) => {
      const msg = event.data;
      if (msg.jobId !== request.jobId) return;

      if (msg.type === 'log') {
        callbacks?.onLog?.(msg.message);
      } else if (msg.type === 'progress') {
        callbacks?.onProgress?.(msg.epochLog);
      } else if (msg.type === 'complete') {
        settled = true;
        worker.terminate();
        resolve({
          bundle: msg.bundle,
          stoppedEarly: msg.stoppedEarly,
          trainingTimeMs: msg.trainingTimeMs,
        });
      } else if (msg.type === 'error') {
        settled = true;
        worker.terminate();
        reject(new Error(msg.error));
      }
    };

    worker.onerror = (err) => {
      if (!settled) {
        settled = true;
        worker.terminate();
        reject(new Error(err.message || 'Training worker crashed unexpectedly'));
      }
    };

    worker.postMessage({ type: 'start', payload: request });
  });

  return {
    stop: () => {
      if (!settled) {
        worker.postMessage({ type: 'stop' });
      }
    },
    terminate: () => {
      if (!settled) {
        settled = true;
        worker.terminate();
      }
    },
    promise,
  };
}
