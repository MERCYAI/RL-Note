# RL Notes · 强化学习可视化笔记

基于 MERCYAI 的王树森 DRL 课程学习笔记，按知识依赖重新组织的中文学习网站。

**在线阅读：[mercyai.github.io/RL-Note](https://mercyai.github.io/RL-Note/)**

8 个学习模块，35 个知识点，7 个可操作的教学实验，12 道自测题。包含知识地图、算法对比、全文知识点搜索和浏览器本地阅读进度。两份原始笔记保留在 `notes/`，支持在线阅读与下载。

## 学习路径

1. 强化学习问题、策略、回报与价值
2. Bellman、Monte Carlo、TD 与多步目标
3. Sarsa、Q-learning 与 DQN
4. Replay、PER、Target Network、Double / Dueling DQN
5. 策略梯度、REINFORCE、baseline、A2C 与 GAE
6. TRPO 与 PPO
7. 连续控制、DPG / DDPG、TD3 与 SAC
8. MCTS、AlphaGo 与多智能体 CTDE

GAE、PPO、TD3、SAC 等新增内容标为“延伸阅读”。来源见网站参考页与 `data/content.json`。教学实验是可复现的小规模计算，不是模型训练效果或算法性能排名。

## 本地运行

这是无构建步骤的静态网站。无需安装 npm 依赖。用 HTTP 服务打开，不能直接双击 HTML（浏览器会限制模块与数据加载）。

```bash
python -m http.server 4173
```

访问 `http://localhost:4173`。数值模型和内容引用验证需要 Node.js 22 或更新版本：

```bash
node --test tests/*.test.js
```

## 修改内容

- `data/content.json`：模块、解释、公式、测验、参考文献。
- `js/app.js`、`css/style.css`：导航、阅读界面、搜索与样式。
- `js/labs-core.js`、`js/rl-math.js`：价值估计与 DQN 实验。
- `js/labs-policy.js`、`css/labs-policy.css`：策略梯度、PPO 和连续动作实验。
- `notes/`：原始 Markdown 笔记，保持原文。

Markdown 和公式渲染库已本地保存，阅读时不依赖第三方 CDN。进度和自测答案仅写入当前浏览器的 localStorage，不设账号或后台。

## 发布

GitHub Pages 使用 GitHub Actions。推送到 `main` 后，工作流先验证数值与内容，再将网站目录发布到 Pages。仓库 Settings → Pages 的 Source 应设为 GitHub Actions。

## 来源与许可

课程：[王树森 Deep Reinforcement Learning](https://github.com/wangshusen/DRL)。本网站是个人学习笔记的独立整理，不是课程官方站点。原始笔记的符号和表述保持不变，网站正文另行说明了必要条件与符号约定。

第三方库使用其原始许可证：KaTeX 0.16.22（MIT）、Marked（MIT）；许可证保留在 `assets/vendor/`。本仓库未另行授予课程资料或第三方论文的版权许可。
