import * as tf from '@tensorflow/tfjs';

/**
 * Single-layer TF.js logistic regression baseline for Benchmark Section A comparison.
 * Input shape [inputDim] is derived dynamically from featureDefinitions.length.
 */
export function buildLogisticRegressionModel(inputDim: number, seed: number): tf.Sequential {
  const model = tf.sequential();
  model.add(
    tf.layers.dense({
      inputShape: [inputDim],
      units: 1,
      activation: 'sigmoid',
      kernelInitializer: tf.initializers.glorotUniform({ seed }),
      biasInitializer: 'zeros',
    })
  );

  model.compile({
    optimizer: tf.train.adam(0.01),
    loss: 'binaryCrossentropy',
    metrics: ['accuracy'],
  });

  return model;
}
