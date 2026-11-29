// Small, deterministic teaching experiments. No training curves or model claims.
export const policyLabs = [
  { id: 'policy-gradient', title: '让好动作更常发生', subtitle: '用三个动作理解策略梯度与 baseline', moduleId: 'policy', tag: '策略梯度' },
  { id: 'ppo', title: '给策略更新留一点余地', subtitle: '拖动概率比，看 PPO-Clip 何时进入平台', moduleId: 'trust', tag: 'PPO · 拓展' },
  { id: 'continuous', title: '动作，也可以是一条分布', subtitle: '观察高斯策略与 tanh 动作变换', moduleId: 'continuous', tag: '连续控制' },
];

export function softmax(logits) {
  const maximum = Math.max(...logits);
  const exponentials = logits.map(x => Math.exp(x - maximum));
  const sum = exponentials.reduce((a, b) => a + b, 0);
  return exponentials.map(x => x / sum);
}

/** Exact categorical expectation for a one-state, one-step bandit. */
export function policyGradientStats(logits, rewards, baseline = 0) {
  const probabilities = softmax(logits);
  const samples = probabilities.map((_, action) => probabilities.map((p, j) => ((action === j ? 1 : 0) - p) * (rewards[action] - baseline)));
  const mean = probabilities.map((_, j) => probabilities.reduce((sum, p, action) => sum + p * samples[action][j], 0));
  const variance = probabilities.reduce((sum, p, action) => sum + p * samples[action].reduce((v, x, j) => v + (x - mean[j]) ** 2, 0), 0);
  const expectedReward = probabilities.reduce((sum, p, i) => sum + p * rewards[i], 0);
  const weights = probabilities.map((p, action) => p * probabilities.reduce((sum, pj, j) => sum + ((action === j ? 1 : 0) - pj) ** 2, 0));
  const denominator = weights.reduce((sum, w) => sum + w, 0);
  const optimalBaseline = denominator > 0 ? weights.reduce((sum, w, i) => sum + w * rewards[i], 0) / denominator : 0;
  return { probabilities, samples, mean, variance: Math.max(0, variance), expectedReward, optimalBaseline };
}

export function ppoClippedObjective(ratio, advantage, epsilon = 0.2) {
  const clippedRatio = Math.min(1 + epsilon, Math.max(1 - epsilon, ratio));
  return Math.min(ratio * advantage, clippedRatio * advantage);
}

export function normalDensity(x, mu = 0, sigma = 1) {
  if (!(sigma > 0)) throw new RangeError('sigma must be positive');
  return Math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
}

export function sampleNormal(mu = 0, sigma = 1, random = Math.random) {
  if (!(sigma > 0)) throw new RangeError('sigma must be positive');
  const u1 = Math.min(1 - Number.EPSILON, Math.max(Number.EPSILON, random()));
  const u2 = random();
  return mu + sigma * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function seededRandom(seed) {
  let value = seed >>> 0;
  return () => { value = (Math.imul(1664525, value) + 1013904223) >>> 0; return value / 4294967296; };
}

const fmt = (n, digits = 2) => (Math.abs(n) < 0.5 * 10 ** -digits ? 0 : n).toFixed(digits);
const signed = n => `${n >= 0 ? '+' : '−'}${fmt(Math.abs(n))}`;
const metric = (label, value, detail = '') => `<div class="metric"><span>${label}</span><strong>${value}</strong>${detail ? `<small>${detail}</small>` : ''}</div>`;
const range = (id, title, value, min, max, step = 0.1) => `<label class="control" for="${id}"><span>${title}<output data-value="${id}" for="${id}">${fmt(value)}</output></span><input id="${id}" name="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}"></label>`;

function initLab(container) {
  container.classList.add('policy-lab');
  const events = new AbortController();
  return {
    on: (type, handler) => container.addEventListener(type, handler, { signal: events.signal }),
    cleanup: () => { events.abort(); container.classList.remove('policy-lab'); },
  };
}

function syncRangeValues(container) {
  container.querySelectorAll('input[type="range"]').forEach(input => {
    const output = container.querySelector(`[data-value="${input.id}"]`);
    if (output) output.textContent = fmt(Number(input.value));
  });
}

function plotSvg(title, body, description = '') {
  return `<svg class="policy-plot" viewBox="0 0 640 285" role="img" aria-label="${title}"><title>${title}</title>${description ? `<desc>${description}</desc>` : ''}${body}</svg>`;
}

function mountGradient(container) {
  const lifecycle = initLab(container);
  let logits = [-0.3, 0.4, -0.1];
  let rewards = [1, 4, -1];
  let baseline = 0;
  let updates = 0;
  const learningRate = 0.3;
  container.innerHTML = `<div class="lab-panel">
    <div class="policy-intro"><span class="pill">单状态 · 三动作</span><p>策略给动作分配概率。改变奖励与 baseline，观察哪些动作会被鼓励，以及梯度的随机波动。</p></div>
    <div class="policy-action-controls">${['A', 'B', 'C'].map((name, i) => `<section class="policy-action-card"><h4>动作 ${name}</h4><div class="probability-track"><div data-probability="${i}"></div></div><p class="policy-prob" data-prob-label="${i}"></p>${range(`pg-reward-${i}`, '奖励 R', rewards[i], -4, 8, 0.1)}${range(`pg-logit-${i}`, '偏好 logit', logits[i], -4, 4, 'any')}</section>`).join('')}</div>
    <div class="lab-controls">${range('pg-baseline', '与动作无关的 baseline b', baseline, -4, 8, 'any')}<div class="policy-buttons"><button type="button" class="button button-secondary" data-action="optimal">使用方差最小的 b</button><button type="button" class="button" data-action="step">执行一次梯度上升</button><button type="button" class="button button-secondary" data-action="reset">重置</button></div></div>
    <div class="policy-formula">g(a) = (R(a) − b) · ∇<sub>logits</sub> log π(a)</div>
    <div class="metric-grid" data-metrics></div>
    <div class="policy-gradient-table" data-gradient-table></div>
    <p class="policy-live" data-live role="status" aria-live="polite"></p>
    <div class="lab-note"><strong>baseline 影响方差，不改变期望。</strong>这里只允许一个对所有动作相同的 b。表格对三种动作精确求期望；“梯度上升”用这个期望更新 logits（学习率 0.3），不是一次随机 REINFORCE 更新。方差是三维梯度协方差矩阵的迹。任意 baseline 并不保证降方差；按钮计算的是这个单步例子、当前 logit 参数化下的最优常数。</div>
  </div>`;

  function render(message = '') {
    const stats = policyGradientStats(logits, rewards, baseline);
    const zero = policyGradientStats(logits, rewards, 0);
    stats.probabilities.forEach((p, i) => {
      container.querySelector(`[data-probability="${i}"]`).style.width = `${p * 100}%`;
      container.querySelector(`[data-prob-label="${i}"]`).textContent = `π(${['A', 'B', 'C'][i]}) = ${fmt(100 * p, 1)}%`;
      const logit = container.querySelector(`#pg-logit-${i}`);
      // Expand the editable range when repeated gradient updates leave its original range.
      logit.min = String(Math.min(-4, Math.floor(logits[i])));
      logit.max = String(Math.max(4, Math.ceil(logits[i])));
      logit.value = String(logits[i]);
      container.querySelector(`#pg-reward-${i}`).value = String(rewards[i]);
    });
    container.querySelector('#pg-baseline').value = String(baseline);
    syncRangeValues(container);
    container.querySelector('[data-metrics]').innerHTML = metric('期望奖励', fmt(stats.expectedReward)) + metric('b = 0 的梯度方差', fmt(zero.variance, 3)) + metric('当前 b 的梯度方差', fmt(stats.variance, 3), stats.variance <= zero.variance + 1e-10 ? '波动不大于 b = 0' : '这个 baseline 增大了波动');
    container.querySelector('[data-gradient-table]').innerHTML = `<table><caption>同一个策略下，期望梯度保持一致</caption><thead><tr><th scope="col">期望梯度</th>${['A', 'B', 'C'].map(x => `<th scope="col">logit ${x}</th>`).join('')}</tr></thead><tbody><tr><th scope="row">b = 0</th>${zero.mean.map(x => `<td>${signed(x)}</td>`).join('')}</tr><tr><th scope="row">b = ${fmt(baseline)}</th>${stats.mean.map(x => `<td>${signed(x)}</td>`).join('')}</tr></tbody></table>`;
    container.querySelector('[data-live]').textContent = message || `已更新 ${updates} 次。正梯度会提高对应 logit，最终概率由所有 logits 一起决定。`;
  }
  lifecycle.on('input', event => {
    const { id, value } = event.target;
    if (id?.startsWith('pg-reward-')) rewards[Number(id.slice(-1))] = Number(value);
    else if (id?.startsWith('pg-logit-')) logits[Number(id.slice(-1))] = Number(value);
    else if (id === 'pg-baseline') baseline = Number(value);
    else return;
    render();
  });
  lifecycle.on('click', event => {
    const action = event.target.closest('[data-action]')?.dataset.action;
    if (action === 'optimal') {
      baseline = policyGradientStats(logits, rewards).optimalBaseline;
      render(`b 已设为 ${fmt(baseline, 3)}。这个值让当前单步例子的梯度总方差最小。`);
    } else if (action === 'step') {
      const stats = policyGradientStats(logits, rewards, baseline);
      logits = logits.map((x, i) => x + learningRate * stats.mean[i]);
      updates += 1;
      render(`完成第 ${updates} 次期望梯度上升。再改变 baseline，检查期望梯度是否改变。`);
    } else if (action === 'reset') {
      logits = [-0.3, 0.4, -0.1]; rewards = [1, 4, -1]; baseline = 0; updates = 0; render('已恢复初始策略、奖励和 baseline。');
    }
  });
  render();
  return lifecycle.cleanup;
}

function mountPpo(container) {
  const lifecycle = initLab(container);
  let ratio = 1.35, epsilon = 0.2, advantage = 1;
  container.innerHTML = `<div class="lab-panel">
    <div class="policy-intro"><span class="pill">PPO-Clip · 单个样本的目标</span><p>概率比 ρ = π<sub>new</sub>(a|s) / π<sub>old</sub>(a|s)。ρ 大于 1，表示这个动作在新策略下更常出现。</p></div>
    <div class="lab-canvas" data-plot></div>
    <div class="policy-legend"><span><i class="legend-solid"></i>PPO 裁剪目标</span><span><i class="legend-dashed"></i>未裁剪目标 ρA</span><span><i class="legend-band"></i>1 ± ε 区间</span></div>
    <div class="lab-controls policy-three-controls">${range('ppo-ratio', '概率比 ρ', ratio, 0, 2, 0.01)}${range('ppo-epsilon', '裁剪幅度 ε', epsilon, 0.05, 0.4, 0.01)}${range('ppo-advantage', '优势 A', advantage, -3, 3, 0.1)}</div>
    <div class="policy-buttons"><button type="button" class="button button-secondary" data-action="positive">好动作：A = +1</button><button type="button" class="button button-secondary" data-action="negative">差动作：A = −1</button><button type="button" class="button button-secondary" data-action="reset">重置</button></div>
    <div class="policy-formula">L = min(ρ · A, clip(ρ, 1 − ε, 1 + ε) · A)</div>
    <div class="metric-grid" data-metrics></div>
    <p class="policy-live" data-live role="status" aria-live="polite"></p>
    <div class="lab-note"><strong>裁剪的是目标中的激励，不是强行截断策略概率。</strong>当 A &gt; 0 时，ρ 超过 1 + ε 后不再从这个样本获得额外收益；当 A &lt; 0 时，ρ 低于 1 − ε 后也进入平台。反方向变差仍会受到惩罚。共享参数、其他样本及优化步骤仍可能让 ρ 越界，因此 PPO-Clip 不是严格的信赖域约束。图中是单个样本，不包含熵奖励、价值损失或整批样本平均。</div>
  </div>`;
  function render() {
    container.querySelector('#ppo-ratio').value = ratio;
    container.querySelector('#ppo-epsilon').value = epsilon;
    container.querySelector('#ppo-advantage').value = advantage;
    syncRangeValues(container);
    const left = 62, right = 610, top = 22, bottom = 241;
    const x = r => left + r / 2 * (right - left);
    const extent = Math.max(1, Math.abs(advantage) * 2.2);
    const y = val => bottom - ((val + extent) / (2 * extent)) * (bottom - top);
    const path = fn => Array.from({ length: 201 }, (_, i) => `${i ? 'L' : 'M'}${x(i / 100).toFixed(2)},${y(fn(i / 100)).toFixed(2)}`).join(' ');
    const objective = ppoClippedObjective(ratio, advantage, epsilon);
    let svg = `<rect x="${x(1 - epsilon)}" y="${top}" width="${x(1 + epsilon) - x(1 - epsilon)}" height="${bottom - top}" fill="var(--accent, #7554d8)" opacity="0.08"/>`;
    [-extent, -extent / 2, 0, extent / 2, extent].forEach(v => { svg += `<line x1="${left}" y1="${y(v)}" x2="${right}" y2="${y(v)}" class="plot-grid"/><text x="${left - 11}" y="${y(v) + 5}" text-anchor="end" class="plot-label">${fmt(v, 1)}</text>`; });
    [0, 0.5, 1, 1.5, 2].forEach(v => { svg += `<text x="${x(v)}" y="265" text-anchor="middle" class="plot-label">${fmt(v, 1)}</text>`; });
    svg += `<line x1="${left}" y1="${y(0)}" x2="${right}" y2="${y(0)}" class="plot-axis"/><line x1="${x(1)}" y1="${top}" x2="${x(1)}" y2="${bottom}" class="plot-axis"/><path d="${path(r => r * advantage)}" class="plot-unclipped"/><path d="${path(r => ppoClippedObjective(r, advantage, epsilon))}" class="plot-main"/><line x1="${x(ratio)}" y1="${y(objective)}" x2="${x(ratio)}" y2="${bottom}" class="plot-guide"/><circle cx="${x(ratio)}" cy="${y(objective)}" r="6.5" class="plot-point"/><text x="${right}" y="282" text-anchor="end" class="plot-label">概率比 ρ</text><text x="${left}" y="15" class="plot-label">目标 L（越大越好）</text>`;
    container.querySelector('[data-plot]').innerHTML = plotSvg('PPO 裁剪目标随概率比 ρ 变化', svg, `当前优势 ${advantage}，概率比 ρ = ${ratio}，裁剪幅度 ${epsilon}，目标 ${fmt(objective, 3)}。`);
    const clippedRatio = Math.min(1 + epsilon, Math.max(1 - epsilon, ratio));
    container.querySelector('[data-metrics]').innerHTML = metric('未裁剪项 ρA', fmt(ratio * advantage, 3)) + metric('裁剪项 clip(ρ)A', fmt(clippedRatio * advantage, 3)) + metric('取两者较小值', fmt(objective, 3));
    const plateau = advantage > 0 ? ratio > 1 + epsilon : advantage < 0 ? ratio < 1 - epsilon : true;
    container.querySelector('[data-live]').textContent = advantage === 0 ? 'A = 0：这个样本对策略没有鼓励或惩罚，整条目标曲线为零。' : plateau ? '当前位于平台：继续沿这个方向改变概率比，不会增加该样本的裁剪目标。' : '当前仍在斜线段：这个样本的目标仍随概率比变化。';
  }
  lifecycle.on('input', event => {
    const { id, value } = event.target;
    if (id === 'ppo-ratio') ratio = Number(value);
    else if (id === 'ppo-epsilon') epsilon = Number(value);
    else if (id === 'ppo-advantage') advantage = Number(value);
    else return;
    render();
  });
  lifecycle.on('click', event => {
    const action = event.target.closest('[data-action]')?.dataset.action;
    if (action === 'positive') advantage = 1;
    else if (action === 'negative') advantage = -1;
    else if (action === 'reset') { ratio = 1.35; epsilon = 0.2; advantage = 1; }
    else return;
    render();
  });
  render();
  return lifecycle.cleanup;
}

function mountContinuous(container) {
  const lifecycle = initLab(container);
  let mu = 0.3, sigma = 0.65, squashed = true, seed = 19;
  let standardSamples = [];
  const drawStandardSamples = () => { const random = seededRandom(seed); standardSamples = Array.from({ length: 12 }, () => sampleNormal(0, 1, random)); };
  drawStandardSamples();
  container.innerHTML = `<div class="lab-panel">
    <div class="policy-intro"><span class="pill">一维连续动作</span><p>确定性策略给出一个动作；随机策略给出一条分布，再从中采样。σ 控制分布宽度，μ 控制中心。</p></div>
    <div class="lab-canvas" data-plot></div>
    <div class="policy-legend"><span><i class="legend-solid"></i>原始高斯密度 p(u)</span><span><i class="legend-dashed"></i>均值 μ</span><span><i class="legend-dot"></i>本次原始样本 u</span></div>
    <div class="lab-controls">${range('gauss-mu', '均值 μ', mu, -2, 2, 0.05)}${range('gauss-sigma', '标准差 σ', sigma, 0.15, 1.5, 0.05)}<label class="policy-checkbox"><input id="gauss-tanh" type="checkbox" checked><span>将输出动作压缩为 a = tanh(u)</span></label></div>
    <div class="policy-buttons"><button type="button" class="button" data-action="sample">重新采样 12 个动作</button><button type="button" class="button button-secondary" data-action="reset">重置</button></div>
    <div class="policy-formula" data-formula></div>
    <div class="metric-grid" data-metrics></div>
    <div class="policy-samples"><h4 data-sample-heading></h4><div class="sample-strip" data-samples></div></div>
    <p class="policy-live" data-live role="status" aria-live="polite"></p>
    <div class="lab-note"><strong>图中曲线始终是变换前的高斯密度。</strong>开启 tanh 时，下方动作样本才会被压缩到 (−1, 1)，变换后的分布不再是高斯。μ 对应“取均值动作”，不是 tanh 后动作分布的数学期望。SAC 常使用这种压缩高斯策略，计算动作的 log 概率时还需 Jacobian 修正。本实验仅展示分布与采样，没有执行 SAC 训练；拖动参数时复用同一组标准正态噪声，方便比较。</div>
  </div>`;
  function render() {
    container.querySelector('#gauss-mu').value = mu;
    container.querySelector('#gauss-sigma').value = sigma;
    container.querySelector('#gauss-tanh').checked = squashed;
    syncRangeValues(container);
    const samples = standardSamples.map(z => mu + sigma * z);
    const actions = samples.map(u => squashed ? Math.tanh(u) : u);
    const left = 58, right = 610, top = 25, bottom = 228;
    const x = u => left + (u + 5) / 10 * (right - left);
    const peak = normalDensity(mu, mu, sigma);
    const y = d => bottom - d / (peak * 1.15) * (bottom - top);
    const path = Array.from({ length: 301 }, (_, i) => { const u = -5 + 10 * i / 300; return `${i ? 'L' : 'M'}${x(u).toFixed(2)},${y(normalDensity(u, mu, sigma)).toFixed(2)}`; }).join(' ');
    let svg = '';
    [0, peak / 2, peak].forEach(d => { svg += `<line x1="${left}" y1="${y(d)}" x2="${right}" y2="${y(d)}" class="plot-grid"/><text x="${left - 10}" y="${y(d) + 5}" text-anchor="end" class="plot-label">${fmt(d, 2)}</text>`; });
    [-4, -2, 0, 2, 4].forEach(u => { svg += `<text x="${x(u)}" y="266" text-anchor="middle" class="plot-label">${u}</text>`; });
    svg += `<path d="${path} L ${right},${bottom} L ${left},${bottom} Z" fill="var(--accent, #7554d8)" opacity="0.08"/><path d="${path}" class="plot-main"/><line x1="${x(mu)}" y1="${top}" x2="${x(mu)}" y2="${bottom}" class="plot-guide"/><text x="${x(mu) + 8}" y="19" class="plot-label">μ = ${fmt(mu)}</text><line x1="${left}" y1="${bottom}" x2="${right}" y2="${bottom}" class="plot-axis"/>`;
    samples.forEach((u, i) => {
      if (u >= -5 && u <= 5) svg += `<circle cx="${x(u)}" cy="${239 + (i % 2) * 7}" r="3.8" class="sample-point"><title>样本 ${i + 1}：u = ${fmt(u, 3)}</title></circle>`;
    });
    svg += `<text x="${left}" y="15" class="plot-label">概率密度 p(u)</text><text x="${right}" y="282" text-anchor="end" class="plot-label">原始动作 u</text>`;
    container.querySelector('[data-plot]').innerHTML = plotSvg('高斯策略的密度和采样值', svg, `均值 ${mu}，标准差 ${sigma}。图只展示 u 在负五到五之间的密度；分布本身无界。`);
    container.querySelector('[data-formula]').innerHTML = squashed ? 'z ∼ N(0, 1),　u = μ + σz,　a = tanh(u)' : 'z ∼ N(0, 1),　a = μ + σz';
    container.querySelector('[data-metrics]').innerHTML = metric('取均值时的动作', fmt(squashed ? Math.tanh(mu) : mu, 3), squashed ? 'tanh(μ)' : 'μ') + metric('原始分布标准差', fmt(sigma), 'σ 越大，原始动作越分散') + metric('本批动作均值', fmt(actions.reduce((a, b) => a + b, 0) / actions.length, 3), '12 个样本的统计量');
    container.querySelector('[data-sample-heading]').textContent = squashed ? '变换后的动作 a = tanh(u)' : '输出动作 a = u';
    container.querySelector('[data-samples]').innerHTML = actions.map((a, i) => `<span class="sample-chip" title="原始 u = ${fmt(samples[i], 4)}" style="--sample-delay:${i * 22}ms">${fmt(a, 2)}</span>`).join('');
    const outside = samples.filter(u => u < -5 || u > 5).length;
    container.querySelector('[data-live]').textContent = `固定种子 ${seed} · ${squashed ? '所有输出动作已通过 tanh 压缩。' : '原始高斯动作没有范围限制。'}${outside ? `有 ${outside} 个原始样本超出图中显示的 [−5, 5] 范围，下方仍完整列出。` : '上图显示范围为 [−5, 5]，高斯分布本身并未截断。'}`;
  }
  lifecycle.on('input', event => {
    const { id, value, checked } = event.target;
    if (id === 'gauss-mu') mu = Number(value);
    else if (id === 'gauss-sigma') sigma = Number(value);
    else if (id === 'gauss-tanh') squashed = checked;
    else return;
    render();
  });
  lifecycle.on('click', event => {
    const action = event.target.closest('[data-action]')?.dataset.action;
    if (action === 'sample') { seed += 1; drawStandardSamples(); }
    else if (action === 'reset') { mu = 0.3; sigma = 0.65; squashed = true; seed = 19; drawStandardSamples(); }
    else return;
    render();
  });
  render();
  return lifecycle.cleanup;
}

export function mountPolicyLab(container, id) {
  if (!(container instanceof Element)) throw new TypeError('A DOM container is required');
  if (id === 'policy-gradient') return mountGradient(container);
  if (id === 'ppo') return mountPpo(container);
  if (id === 'continuous') return mountContinuous(container);
  throw new RangeError(`Unknown policy lab: ${id}`);
}
