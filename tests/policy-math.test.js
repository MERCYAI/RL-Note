import test from 'node:test';
import assert from 'node:assert/strict';
import { softmax, policyGradientStats, ppoClippedObjective, normalDensity, sampleNormal } from '../js/labs-policy.js';

const near = (actual, expected, tolerance = 1e-10) => assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} differs from ${expected}`);

test('softmax stays normalized and finite for large logits', () => {
  const probabilities = softmax([1000, 1001, 999]);
  near(probabilities.reduce((a, b) => a + b, 0), 1);
  assert.ok(probabilities.every(p => Number.isFinite(p) && p > 0 && p < 1));
  softmax([0, 1, -1]).forEach((p, i) => near(p, probabilities[i]));
});

test('an action-independent baseline preserves the exact policy gradient', () => {
  const logits = [-0.3, 0.4, -0.1], rewards = [1, 4, -1];
  const reference = policyGradientStats(logits, rewards, 0);
  for (const baseline of [-5, 1, 4, 8]) {
    const stats = policyGradientStats(logits, rewards, baseline);
    stats.mean.forEach((g, i) => near(g, reference.mean[i]));
  }
  // Independent analytic derivative of expected reward under softmax.
  reference.mean.forEach((g, i) => near(g, reference.probabilities[i] * (rewards[i] - reference.expectedReward)));
  near(reference.mean.reduce((a, b) => a + b, 0), 0);
});

test('the score-norm-weighted constant baseline minimizes total gradient variance', () => {
  const logits = [-0.3, 0.4, -0.1], rewards = [1, 4, -1];
  const baseline = policyGradientStats(logits, rewards).optimalBaseline;
  const minimum = policyGradientStats(logits, rewards, baseline).variance;
  for (let candidate = -4; candidate <= 8; candidate += 0.1) {
    assert.ok(minimum <= policyGradientStats(logits, rewards, candidate).variance + 1e-10);
  }
  // A badly chosen baseline can increase variance, despite unchanged expectation.
  assert.ok(policyGradientStats(logits, rewards, 8).variance > policyGradientStats(logits, rewards, 0).variance);
});

test('PPO clipping plateaus only in the improvement direction for each advantage sign', () => {
  near(ppoClippedObjective(1.5, 1, 0.2), 1.2);
  near(ppoClippedObjective(0.5, 1, 0.2), 0.5);
  near(ppoClippedObjective(0.5, -1, 0.2), -0.8);
  near(ppoClippedObjective(1.5, -1, 0.2), -1.5);
  near(ppoClippedObjective(1.8, 0, 0.2), 0);
  near(ppoClippedObjective(1.2, 2, 0.2), 2.4);
  near(ppoClippedObjective(0.8, -2, 0.2), -1.6);
});

test('normal density integrates to one and rejects a nonpositive scale', () => {
  let integral = 0;
  const step = 0.002;
  for (let x = -8; x < 8; x += step) integral += normalDensity(x) * step;
  near(integral, 1, 1e-9);
  near(normalDensity(0.3, 0.3, 0.65), 1 / (0.65 * Math.sqrt(2 * Math.PI)));
  assert.throws(() => normalDensity(0, 0, 0), RangeError);
  assert.throws(() => sampleNormal(0, -1), RangeError);
});

test('Box–Muller sampling has the requested mean and variance with a fixed seed', () => {
  let seed = 19;
  const random = () => { seed = (Math.imul(1664525, seed) + 1013904223) >>> 0; return seed / 4294967296; };
  let sum = 0, squared = 0;
  const count = 50000;
  for (let i = 0; i < count; i += 1) {
    const value = sampleNormal(0.3, 0.65, random);
    sum += value;
    squared += value * value;
  }
  const mean = sum / count;
  near(mean, 0.3, 0.015);
  near(squared / count - mean * mean, 0.65 ** 2, 0.015);
  assert.ok(Number.isFinite(sampleNormal(0, 1, () => 0)));
});
