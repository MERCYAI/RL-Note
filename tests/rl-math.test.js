import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GRID, gridTransition, actionValues, valueIterationStep,
  discountedReturn, nStepTarget, controlTargets, dqnTargets, duelingValues
} from '../js/rl-math.js';

function close(actual, expected, tolerance = 1e-10) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} ≠ ${expected}`);
}

test('the fixed five-step episode has the advertised discounted return', () => {
  const rewards = [1, 0, -1, 2, 5];
  close(discountedReturn(rewards, 0.9), 4.9285);
  close(discountedReturn(rewards, 0), 1);
  close(discountedReturn(rewards, 1), 7);
  close(discountedReturn([], 0.9), 0);
});

test('a return obeys the one-step reward-plus-discounted-tail identity', () => {
  const rewards = [2, -3, 1, 7];
  for (const gamma of [0, 0.5, 0.95, 1]) {
    close(discountedReturn(rewards, gamma), rewards[0] + gamma * discountedReturn(rewards.slice(1), gamma));
  }
});

test('n-step TD includes the correctly discounted bootstrap before termination', () => {
  close(nStepTarget([1, 0, -1, 2, 5], 0.9, 3, 4), 3.106);
  close(nStepTarget([1, 0, -1, 2, 5], 0.9, 1, 4), 4.6);
  close(nStepTarget([1, 0, -1, 2, 5], 0, 3, 100), 1);
});

test('reaching the known episode end removes bootstrap, even with an erroneous terminal estimate', () => {
  const rewards = [1, 0, -1, 2, 5];
  for (const n of [5, 8]) {
    for (const terminalEstimate of [-1000, 0, 1000]) {
      close(nStepTarget(rewards, 0.9, n, terminalEstimate), 4.9285);
    }
  }
});

test('grid collisions remain in place and incur the ordinary step reward', () => {
  assert.deepEqual(gridTransition(0, 0), { next: 0, reward: -0.04, terminal: false });
  assert.deepEqual(gridTransition(0, 3), { next: 0, reward: -0.04, terminal: false });
  assert.deepEqual(gridTransition(5, 1), { next: 5, reward: -0.04, terminal: false });
});

test('grid terminal rewards are received on entry, without terminal bootstrapping', () => {
  assert.deepEqual(gridTransition(3, 1), { next: 4, reward: 1, terminal: true });
  assert.deepEqual(gridTransition(13, 1), { next: 14, reward: -1, terminal: true });
  assert.deepEqual(gridTransition(4, 2), { next: 4, reward: 0, terminal: true });
  const arbitraryValues = Array(20).fill(1234);
  close(actionValues(3, arbitraryValues, 0.9)[1], 1);
  close(actionValues(13, arbitraryValues, 0.9)[1], -1);
});

test('the grid performs synchronous sweeps rather than propagating in-place within a sweep', () => {
  const initial = Array(20).fill(0);
  const first = valueIterationStep(initial, 0.9);
  assert.deepEqual(initial, Array(20).fill(0), 'the input values must remain unchanged');
  close(first.values[3], 1);
  close(first.values[2], -0.04);
  close(first.delta, 1);
  const second = valueIterationStep(first.values, 0.9);
  close(second.values[2], 0.86);
});

test('value iteration converges to the known shortest-path return and a Bellman fixed point', () => {
  let values = Array(20).fill(0);
  for (let i = 0; i < 100; i++) values = valueIterationStep(values, 0.9).values;
  // From s15, six ordinary moves precede the seventh move into the +1 terminal.
  close(values[15], 0.3440174);
  close(valueIterationStep(values, 0.9).delta, 0);
  for (const state of [...GRID.walls, ...Object.keys(GRID.terminals).map(Number)]) {
    close(values[state], 0);
  }
});

test('the discounted Bellman optimality operator is a sup-norm contraction', () => {
  const a = Array.from({ length: 20 }, (_, i) => Math.sin(i) * 4);
  const b = Array.from({ length: 20 }, (_, i) => Math.cos(i) * 3);
  const distance = (x, y) => Math.max(...x.map((v, i) => Math.abs(v - y[i])));
  for (const gamma of [0, 0.5, 0.99]) {
    const nextDistance = distance(valueIterationStep(a, gamma).values, valueIterationStep(b, gamma).values);
    assert.ok(nextDistance <= gamma * distance(a, b) + 1e-10);
  }
});

test('Sarsa uses the sampled action while Q-learning uses the greedy action', () => {
  const transition = { reward: -1, gamma: 0.9, nextValues: [2, -1, 4], nextAction: 0 };
  const target = controlTargets(transition);
  close(target.sarsa, 0.8);
  close(target.qLearning, 2.6);
  close(controlTargets({ ...transition, nextAction: 1 }).sarsa, -1.9);
  const greedy = controlTargets({ ...transition, nextAction: 2 });
  close(greedy.sarsa, greedy.qLearning);
});

test('both TD control targets reduce to the immediate reward on termination or at gamma zero', () => {
  const transition = { reward: -7, gamma: 0.9, nextValues: [99, 100, 101], nextAction: 0 };
  assert.deepEqual(controlTargets({ ...transition, terminal: true }), { sarsa: -7, qLearning: -7 });
  assert.deepEqual(controlTargets({ ...transition, gamma: 0 }), { sarsa: -7, qLearning: -7 });
});

test('Double DQN selects with online values and evaluates with target values', () => {
  const transition = { reward: 0.5, gamma: 0.9, online: [2.4, 3.1, 2.8], target: [3.2, 2.5, 2.7] };
  const result = dqnTargets(transition);
  assert.equal(result.selected, 1);
  assert.equal(result.targetBest, 0);
  close(result.dqn, 3.38);
  close(result.double, 2.75);
  const changedOnline = dqnTargets({ ...transition, online: [2.4, 2.6, 100] });
  close(changedOnline.dqn, result.dqn);
  close(changedOnline.double, 2.93);
});

test('DQN and Double DQN coincide for identical networks and omit terminal continuation', () => {
  const transition = { reward: -2, gamma: 0.95, online: [-4, 1, 3], target: [-4, 1, 3] };
  const sameNetworks = dqnTargets(transition);
  close(sameNetworks.dqn, sameNetworks.double);
  const terminal = dqnTargets({ ...transition, terminal: true, target: [1000, 2000, 3000] });
  close(terminal.dqn, -2);
  close(terminal.double, -2);
});

test('dueling aggregation has mean Q equal to V and preserves action-value differences', () => {
  const q = duelingValues(2, [1, -0.5, 0.5]);
  close(q.reduce((sum, v) => sum + v, 0) / q.length, 2);
  close(q[0] - q[1], 1.5);
  close(q[1] - q[2], -1);
});

test('dueling Q values are invariant to a common offset of the advantage branch', () => {
  const advantages = [1, -0.5, 0.5];
  const original = duelingValues(2, advantages);
  const shifted = duelingValues(2, advantages.map(v => v + 100));
  original.forEach((v, i) => close(shifted[i], v));
  close(duelingValues(3, [99])[0], 3);
});
