# 王树森《深度强化学习 DRL》主题归纳整合版

> 来源笔记：`王树森_深度强化学习DRL_视频学习笔记.md`  
> 整理目标：不再按课程顺序排列，而是按“问题、方法、改进、对比”的方式重组。  
> 适用方式：用于系统复习、算法横向比较、面试/考试前快速回顾。

---

## 0. 如何阅读这套笔记

深度强化学习不是一串互不相关的算法名。更好的读法是抓住几条主线：

1. **价值估计主线**：先学会评价状态或动作有多好，再由价值函数导出决策。Sarsa、Q-Learning、DQN、Double DQN、Dueling DQN 都属于这条线。
2. **策略优化主线**：直接学习策略，让好动作出现概率更高。Policy Gradient、REINFORCE、TRPO 属于这条线。
3. **Actor-Critic 主线**：Actor 负责行动，Critic 负责评价，把策略优化和值函数估计结合起来。A2C、DPG、连续随机策略都可以放进这条线理解。
4. **采样与自举主线**：强化学习没有完整监督标签，很多 target 都是“采样奖励 + 自己估计的未来价值”。Monte Carlo、TD、multi-step TD、bootstrapping 是理解公式的钥匙。
5. **函数近似主线**：状态空间太大时，用神经网络近似 $V(s)$、$Q(s,a)$ 或 $\pi(a\mid s)$。DQN 和深度策略梯度都是这个思想。

后面每个方法都可以用同一组问题来读：

- 它要解决什么问题？
- 它继承了前面哪个方法的思想？
- 它的核心 target 或优化目标是什么？
- 它用了 sampling、bootstrapping、function approximation 中的哪些东西？
- 它相比前一个方法稳定在哪里，又引入了什么新问题？

---

## 1. 强化学习问题的统一建模

### 1.1 Agent、Environment 与交互过程

强化学习研究的是一个智能体如何通过与环境交互来学习决策。每一步交互可以写成：

$$
S_t \rightarrow A_t \rightarrow R_t, S_{t+1}
$$

含义是：

- 智能体观察当前状态 $S_t$。
- 智能体根据策略选择动作 $A_t$。
- 环境返回即时奖励 $R_t$ 和下一状态 $S_{t+1}$。

完整轨迹可写成：

$$
\tau=(S_0,A_0,R_0,S_1,A_1,R_1,\ldots)
$$

强化学习的目标不是让某一步奖励最大，而是让长期累计回报最大。

### 1.2 状态、动作、奖励、状态转移

**状态** $s$ 表示智能体当前可用于决策的信息。  
**动作** $a$ 表示智能体可做出的选择。  
**奖励** $r$ 是环境对动作结果的即时反馈。  
**状态转移** 描述执行动作后环境如何变化：

$$
p(s'\mid s,a)=\mathbb P(S_{t+1}=s'\mid S_t=s,A_t=a)
$$

强化学习的不确定性主要来自两处：

- 策略可能是随机的，同一状态下不一定总选同一动作。
- 环境可能是随机的，同一状态动作对不一定转移到同一下一状态。

### 1.3 策略：随机策略与确定策略

策略描述“在某个状态下如何选择动作”。

随机策略写作：

$$
\pi(a\mid s)=\mathbb P(A=a\mid S=s)
$$

它输出动作概率分布。离散动作中，策略网络通常用 softmax 输出每个动作的概率。

确定策略写作：

$$
a=\mu(s)
$$

它直接输出一个动作，常见于连续控制，例如机械臂力矩、方向盘角度、机器人关节速度。

### 1.4 Return 与折扣因子

从时刻 $t$ 开始的累计回报为：

$$
U_t=R_t+R_{t+1}+R_{t+2}+\cdots
$$

折扣回报为：

$$
U_t=R_t+\gamma R_{t+1}+\gamma^2R_{t+2}+\cdots
$$

递推形式：

$$
U_t=R_t+\gamma U_{t+1}
$$

其中 $\gamma\in[0,1]$ 是折扣因子。

- $\gamma$ 小：更重视短期奖励。
- $\gamma$ 接近 1：更重视长期奖励。
- 折扣还能避免无限时长任务中回报发散。

### 1.5 状态价值、动作价值与优势函数

状态价值函数：

$$
V^\pi(s)=\mathbb E_\pi[U_t\mid S_t=s]
$$

表示从状态 $s$ 出发，之后按照策略 $\pi$ 行动，期望能获得多少回报。

动作价值函数：

$$
Q^\pi(s,a)=\mathbb E_\pi[U_t\mid S_t=s,A_t=a]
$$

表示在状态 $s$ 先执行动作 $a$，之后按照策略 $\pi$ 行动，期望能获得多少回报。

二者关系：

$$
V^\pi(s)=\sum_{a\in\mathcal A}\pi(a\mid s)Q^\pi(s,a)
$$

优势函数：

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

它衡量动作 $a$ 比状态 $s$ 下的平均动作好多少。这个量在策略梯度和 Actor-Critic 中极其重要，因为策略更新真正关心的往往不是“绝对得分高不高”，而是“比正常水平好不好”。

---

## 2. 从回报到价值函数：Bellman、TD 与 Bootstrapping

### 2.1 Bellman 思想

强化学习公式看似复杂，核心其实是一个递推：

$$
U_t=R_t+\gamma U_{t+1}
$$

对回报取条件期望，就得到价值函数的递推关系。直觉上：

> 当前价值 = 当前即时奖励 + 折扣后的未来价值。

这就是 Bellman 思想。它让我们不必一次性看完整个未来，而可以用“眼前一步 + 未来估计”来学习。

### 2.2 Monte Carlo：等完整回报

Monte Carlo 方法等一条 episode 结束后，直接计算真实采样回报：

$$
U_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots
$$

然后用 $U_t$ 作为目标来更新价值函数或策略。

优点：

- 不依赖当前价值函数的估计。
- target 更接近真实采样回报。
- 偏差较小。

缺点：

- 必须等 episode 结束。
- 方差大，因为完整未来受很多随机因素影响。

### 2.3 TD：边走边学

TD learning 不等完整回报，而是用一步真实奖励加下一状态的价值估计构造 target：

$$
y_t=r_t+\gamma V(s_{t+1})
$$

TD error 可写作：

$$
\delta_t=V(s_t)-y_t
$$

如果最小化平方误差：

$$
L=\frac{1}{2}\delta_t^2
$$

就能推动当前估计 $V(s_t)$ 靠近 TD target。

TD 的直觉是：走一步后，世界给了你一个真实奖励，同时你对下一状态还有一个估计，于是可以立刻修正当前估计。

### 2.4 Bootstrapping：用估计更新估计

Bootstrapping 指“用自己的估计值构造训练目标，再更新自己”。例如：

$$
y_t=r_t+\gamma V(s_{t+1})
$$

这里的 $V(s_{t+1})$ 不是环境给出的真值，而是模型当前估计。

优点：

- 学习及时。
- 不需要等完整 episode。
- 通常方差较小。

风险：

- 如果未来价值估计偏了，偏差会传回当前状态。
- 在神经网络近似下，target 也跟着网络变化，容易训练不稳定。

DQN 中的 target network、Double DQN，本质上都在处理 bootstrapping 带来的不稳定或估计偏差。

### 2.5 一步 TD、多步 TD 与 Monte Carlo

一步 TD：

$$
y_t^{(1)}=r_t+\gamma V(s_{t+1})
$$

多步 TD：

$$
y_t^{(n)}
=r_t+\gamma r_{t+1}+\cdots+\gamma^{n-1}r_{t+n-1}
+\gamma^n V(s_{t+n})
$$

Monte Carlo 可看作 $n$ 一直走到 episode 终点，不再接 bootstrap 项。

| 方法 | Target | 是否 bootstrapping | 偏差 | 方差 | 更新时机 |
|---|---|---|---|---|---|
| 一步 TD | $r_t+\gamma V(s_{t+1})$ | 是 | 较大 | 较小 | 立即 |
| 多步 TD | 前 $n$ 步真实奖励 + 第 $n$ 步价值估计 | 是 | 中等 | 中等 | 较快 |
| Monte Carlo | 完整 return $U_t$ | 否 | 较小 | 较大 | episode 结束 |

---

## 3. 值函数控制方法：Sarsa、Q-Learning 与 DQN

### 3.1 值函数方法的核心思想

值函数方法不直接学习策略，而是先学习动作价值：

$$
Q(s,a)
$$

有了 $Q$ 之后，用贪心策略选择动作：

$$
a^*(s)=\arg\max_a Q(s,a)
$$

为了探索，实际行为策略常用 $\epsilon$-greedy：

- 以 $1-\epsilon$ 的概率选择当前 Q 值最大的动作。
- 以 $\epsilon$ 的概率随机选动作。

值函数方法的关键问题是：如何为 $Q(s,a)$ 构造训练目标？

### 3.2 Sarsa：我怎么做，就怎么学

Sarsa 的名字来自五元组：

$$
(S_t,A_t,R_t,S_{t+1},A_{t+1})
$$

它的 TD target 是：

$$
y_t^{\text{Sarsa}}=r_t+\gamma Q(s_{t+1},a_{t+1})
$$

更新：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha
\left[
r_t+\gamma Q(s_{t+1},a_{t+1})-Q(s_t,a_t)
\right]
$$

其中 $a_{t+1}$ 是按照当前行为策略实际采样出来的动作。  
因此 Sarsa 是 **on-policy** 方法：它学习的是自己当前这套行为策略的价值。

直觉：

> 如果我未来仍然会探索、仍然可能犯错，那我现在评价某个状态动作时，也应该把这种探索风险算进去。

所以在悬崖行走问题中，Sarsa 往往会学到更保守的路线。

### 3.3 Q-Learning：我不一定这么做，但我朝最优学

Q-Learning 的 TD target 是：

$$
y_t^{Q}=r_t+\gamma\max_a Q(s_{t+1},a)
$$

更新：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha
\left[
r_t+\gamma\max_aQ(s_{t+1},a)-Q(s_t,a_t)
\right]
$$

它不关心下一步实际采样到哪个动作，而是假设未来会选择 Q 值最大的动作。  
因此 Q-Learning 是 **off-policy** 方法：行为策略可以带探索，目标策略却是贪心策略。

直觉：

> 我现在可以为了探索而乱走，但学习时我要朝“如果未来每步都选最优动作”这个目标靠近。

### 3.4 Sarsa vs Q-Learning

| 对比维度 | Sarsa | Q-Learning |
|---|---|---|
| 策略类型 | On-policy | Off-policy |
| Target | $r_t+\gamma Q(s_{t+1},a_{t+1})$ | $r_t+\gamma\max_a Q(s_{t+1},a)$ |
| 下一动作 | 当前策略实际采样 | 直接取最大 Q 值 |
| 是否考虑探索风险 | 考虑 | 不直接考虑 |
| 行为风格 | 更保守、稳健 | 更激进、追求最优 |
| 适合场景 | 真实世界、试错代价高 | 游戏、仿真、可大量试错 |
| 关键记忆 | 我怎么做，我就怎么学 | 我不一定这么做，但我朝最优学 |

### 3.5 从表格到 DQN：Function Approximation

表格法为每个 $(s,a)$ 存一个 Q 值。但在图像游戏、机器人控制等任务中，状态空间巨大，表格不可行。

DQN 用神经网络近似动作价值：

$$
Q(s,a;w)\approx Q^*(s,a)
$$

离散动作空间中，网络通常输入状态 $s$，输出所有动作的 Q 值：

$$
[Q(s,a_1;w),Q(s,a_2;w),\ldots,Q(s,a_m;w)]
$$

动作选择：

$$
a_t=\arg\max_a Q(s_t,a;w)
$$

DQN 的 TD target：

$$
y_t=r_t+\gamma\max_aQ(s_{t+1},a;w)
$$

损失函数：

$$
L(w)=\frac{1}{2}\left[Q(s_t,a_t;w)-y_t\right]^2
$$

梯度下降：

$$
w\leftarrow w-\alpha
\left[Q(s_t,a_t;w)-y_t\right]\nabla_w Q(s_t,a_t;w)
$$

DQN 的本质是：

> 用神经网络做 Q-Learning，一句话：DQN = Q-learning + 深度神经网络函数近似 + 经验回放 + 目标网络

---

## 4. DQN 的改进：稳定性、样本效率与估计偏差

普通 DQN 把 Q-Learning 和神经网络结合起来，但会遇到几个问题：

- 连续采样的数据高度相关，不适合神经网络训练。
- 每条经验只用一次，样本效率低。
- TD target 依赖同一个正在更新的网络，目标一直移动。
- $\max$ 操作会放大估计噪声，导致高估。
- 网络直接输出 Q 值，无法显式区分“状态本身好”和“动作额外好”。

DQN 的几个经典改进分别对应这些问题。

### 4.1 Experience Replay：打散相关样本，提高样本效率

智能体与环境交互得到 transition：

$$
(s_t,a_t,r_t,s_{t+1})
$$

Experience Replay 把这些 transition 存入 replay buffer。训练时不直接用最新样本，而是从 buffer 中随机采样 mini-batch。

好处：

- 同一条经验可以被多次使用。
- 随机采样打破时间相关性。
- 训练形式更接近监督学习中的 mini-batch SGD。

mini-batch 损失：

$$
L(w)=\frac{1}{2m}\sum_{j=1}^m
\left[Q(s_j,a_j;w)-y_j\right]^2
$$

其中：

$$
y_j=r_j+\gamma\max_aQ(s_{j+1},a;w)
$$

### 4.2 Prioritized Experience Replay：优先学习错得多的经验

普通 replay 是均匀随机抽样。Prioritized Experience Replay 让 TD error 大的样本更容易被抽到。

优先级可设为：

$$
p_i=|\delta_i|+\varepsilon
$$

采样概率：

$$
P(i)=\frac{p_i^\alpha}{\sum_kp_k^\alpha}
$$

直觉：

> 模型在哪些样本上错得更厉害，说明这些样本对当前模型更有训练价值。

非均匀采样会引入偏差，因此用 importance sampling 权重修正：

$$
w_i=\left(\frac{1}{N}\cdot\frac{1}{P(i)}\right)^\beta
$$

### 4.3 Target Network：让 TD target 稳一点

普通 DQN 的 target：

$$
y_t=r_t+\gamma\max_aQ(s_{t+1},a;w)
$$

当前网络 $w$ 既负责被更新，又负责计算 target。这样 target 会随着网络更新不断变化，像追一个一直移动的目标。

Target Network 使用一份较慢更新的网络参数 $w^-$：

$$
y_t=r_t+\gamma\max_aQ(s_{t+1},a;w^-)
$$

在线网络 $w$ 经常更新，目标网络 $w^-$ 隔一段时间复制：

$$
w^-\leftarrow w
$$

或软更新：

$$
w^-\leftarrow \tau w+(1-\tau)w^-
$$

Target Network 主要解决 bootstrapping 中 target 不稳定的问题。

### 4.4 Double DQN：拆开动作选择与动作评价

DQN 容易高估，因为对带噪声的估计取最大值通常偏大：

$$
\mathbb E[\max_iX_i]\ge \max_i x_i
$$

普通 DQN 在 target 中同时完成“选择动作”和“评价动作”：

$$
y_t=r_t+\gamma\max_aQ(s_{t+1},a;w^-)
$$

Double DQN 拆成两步：

先用在线网络选择动作：

$$
a^*=\arg\max_a Q(s_{t+1},a;w)
$$

再用目标网络评价这个动作：

$$
y_t=r_t+\gamma Q(s_{t+1},a^*;w^-)
$$

直觉：

> 不让同一套带噪声的估计既当裁判又当选手，可以缓解最大化导致的高估。

### 4.5 Dueling DQN：分离状态价值与动作优势

优势函数：

$$
A(s,a)=Q(s,a)-V(s)
$$

Dueling Network 把网络分成两条分支：

- 状态价值分支：$V(s)$
- 动作优势分支：$A(s,a)$

再合成 Q 值。直接相加：

$$
Q(s,a)=V(s)+A(s,a)
$$

但这样有不可辨识性，因为对任意常数 $c$：

$$
V(s)+A(s,a)=[V(s)+c]+[A(s,a)-c]
$$

常用修正：

$$
Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal A|}\sum_{a'}A(s,a')
$$

直觉：

> 有些状态下，知道“这个状态本身好不好”比区分每个动作好坏更容易。先学 $V(s)$，再学动作相对优势，可以提高学习效率。

### 4.6 DQN 改进总结

| 方法 | 解决的问题 | 核心做法 |
|---|---|---|
| Experience Replay | 样本相关、样本浪费 | 存入 buffer，随机 mini-batch 训练 |
| Prioritized Replay | 均匀采样不区分学习价值 | TD error 大的样本更常采 |
| Target Network | TD target 不稳定 | 用慢更新网络计算 target |
| Double DQN | $\max$ 操作导致高估 | 在线网络选动作，目标网络评估 |
| Dueling DQN | Q 值混合了状态好坏和动作差异 | 分离 $V(s)$ 与 $A(s,a)$ |

---

## 5. 策略梯度：直接优化策略

### 5.1 为什么需要策略方法

值函数方法先学 $Q(s,a)$，再取：

$$
\arg\max_aQ(s,a)
$$

但这种思路在一些情况下不够方便：

- 连续动作空间中无法枚举所有动作。
- 有些任务天然需要随机策略。
- 直接输出动作概率或动作分布更符合控制需求。

策略方法直接学习：

$$
\pi(a\mid s;\theta)
$$

目标是最大化期望回报：

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]
$$

其中：

$$
R(\tau)=\sum_{t=0}^T\gamma^tr_t
$$

### 5.2 Policy Gradient 的核心公式

策略梯度定理常见形式：

$$
\nabla_\theta J(\theta)
=
\mathbb E_\pi
\left[
\nabla_\theta\log\pi(a_t\mid s_t;\theta)
Q^\pi(s_t,a_t)
\right]
$$

更新：

$$
\theta\leftarrow \theta+\beta\nabla_\theta J(\theta)
$$

直觉：

- 如果动作 $a_t$ 后续价值高，就增加它在状态 $s_t$ 下被选中的概率。
- 如果动作价值低，就降低它被选中的概率。
- $\nabla_\theta\log\pi(a_t\mid s_t;\theta)$ 告诉我们如何改变参数才能提高这次动作的概率。

### 5.3 REINFORCE：用完整回报近似 Q

如果不知道 $Q^\pi(s_t,a_t)$，可以用完整采样回报 $U_t$ 近似：

$$
g_t\approx
\nabla_\theta\log\pi(a_t\mid s_t;\theta)U_t
$$

整条轨迹的梯度估计：

$$
g=\sum_t
\nabla_\theta\log\pi(a_t\mid s_t;\theta)U_t
$$

更新：

$$
\theta\leftarrow\theta+\beta g
$$

REINFORCE 的特点：

- 使用 Monte Carlo return。
- 不 bootstrapping。
- 偏差小，但方差大。
- 需要等一条轨迹结束再更新。

### 5.4 Baseline：降低方差但不改变期望

原始策略梯度中，回报波动很大，会导致训练方向噪声大。可以从 $Q^\pi(s,a)$ 中减去与动作无关的 baseline：

$$
\nabla_\theta J(\theta)
=
\mathbb E_\pi
\left[
\nabla_\theta\log\pi(a_t\mid s_t;\theta)
\left(Q^\pi(s_t,a_t)-b(s_t)\right)
\right]
$$

只要 baseline 不依赖动作，就不改变梯度期望：

$$
\mathbb E_{a\sim\pi}
[\nabla_\theta\log\pi(a\mid s;\theta)b(s)]
=b(s)\nabla_\theta\sum_a\pi(a\mid s;\theta)=0
$$

最常用 baseline 是状态价值：

$$
b(s)=V^\pi(s)
$$

于是：

$$
Q^\pi(s,a)-V^\pi(s)=A^\pi(s,a)
$$

策略梯度变为：

$$
\nabla_\theta J(\theta)
=
\mathbb E_\pi
\left[
\nabla_\theta\log\pi(a_t\mid s_t;\theta)
A^\pi(s_t,a_t)
\right]
$$

直觉：

> 不再奖励“绝对分数高的动作”，而是奖励“比这个状态下平均水平更好的动作”。

---

## 6. Actor-Critic：价值方法与策略方法的结合

### 6.1 Actor 与 Critic 的角色

Actor-Critic 同时使用两个模块：

- Actor：策略网络 $\pi(a\mid s;\theta)$，负责选择动作。
- Critic：价值网络 $V(s;w)$ 或 $Q(s,a;w)$，负责评价当前策略下状态或动作有多好。

它介于纯 value-based 与纯 policy-based 方法之间。

Actor 的问题是：策略梯度方差大。  
Critic 的作用是：提供更稳定的价值估计或 advantage 信号。

### 6.2 动作价值 Critic 的 Actor-Critic

若 Critic 估计动作价值：

$$
q(s,a;w)\approx Q^\pi(s,a)
$$

Critic 使用 TD target：

$$
y_t=r_t+\gamma q(s_{t+1},a_{t+1};w)
$$

TD error：

$$
\delta_t=q(s_t,a_t;w)-y_t
$$

Critic 更新：

$$
w\leftarrow w-\alpha\delta_t\nabla_wq(s_t,a_t;w)
$$

Actor 使用策略梯度：

$$
g_t=
\nabla_\theta\log\pi(a_t\mid s_t;\theta)q(s_t,a_t;w)
$$

Actor 更新：

$$
\theta\leftarrow\theta+\beta g_t
$$

### 6.3 REINFORCE with Baseline

REINFORCE with Baseline 使用：

- 策略网络：$\pi(a\mid s;\theta)$
- 价值网络：$v(s;w)\approx V^\pi(s)$

先计算完整 return：

$$
U_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots
$$

策略梯度估计：

$$
g_t=
\nabla_\theta\log\pi(a_t\mid s_t;\theta)
\left[U_t-v(s_t;w)\right]
$$

价值网络拟合 Monte Carlo return：

$$
L(w)=\frac{1}{2}\sum_t
\left[v(s_t;w)-U_t\right]^2
$$

这里的价值网络是 baseline。它降低方差，但策略更新仍然依赖完整 return。

### 6.4 A2C(Advantage Actor-Critic)：用 TD Advantage 替代完整 Return

A2C 使用状态价值 Critic：

$$
v(s;w)\approx V^\pi(s)
$$

动作价值的 Bellman 近似：

$$
Q^\pi(s_t,a_t)\approx r_t+\gamma V^\pi(s_{t+1})
$$

因此 advantage 可估计为：

$$
\hat A_t=r_t+\gamma v(s_{t+1};w)-v(s_t;w)
$$

Actor 更新：

$$
g_t=\nabla_\theta\log\pi(a_t\mid s_t;\theta)\hat A_t
$$

Critic 的 TD target：

$$
y_t=r_t+\gamma v(s_{t+1};w)
$$

Critic 更新：

$$
w\leftarrow w-\alpha
\left[v(s_t;w)-y_t\right]
\nabla_wv(s_t;w)
$$

A2C 的关键变化是：不再等完整 episode，而是用一步 TD target 构造 advantage。

### 6.5 REINFORCE vs A2C

| 对比维度 | REINFORCE with Baseline | A2C |
|---|---|---|
| 策略更新信号 | $U_t-v(s_t)$ | $r_t+\gamma v(s_{t+1})-v(s_t)$ |
| Target 来源 | 完整 Monte Carlo return | 一步 TD target |
| 是否 bootstrapping | 否 | 是 |
| 更新时机 | episode 结束后 | 每步或短 rollout 后 |
| 偏差 | 较小 | 较大 |
| 方差 | 较大 | 较小 |
| 核心改进 | 加 baseline 降方差 | 用 critic 提供更及时信号 |

### 6.6 多步 A2C：折中 return 与 TD

A2C 也可以使用多步 TD target：

$$
y_t^{(n)}
=r_t+\gamma r_{t+1}+\cdots+\gamma^{n-1}r_{t+n-1}
+\gamma^n v(s_{t+n};w)
$$

对应 advantage：

$$
\hat A_t^{(n)}=y_t^{(n)}-v(s_t;w)
$$

它处在一步 TD 和完整 Monte Carlo 之间：

- 比一步 TD 看得更远，偏差更小。
- 比完整 return 更新更早，方差更小。

---

## 7. 策略更新的稳定化：TRPO

### 7.1 普通策略梯度的问题

普通策略梯度做：

$$
\theta_{\text{new}}=\theta+\beta\nabla_\theta J(\theta)
$$

它告诉我们更新方向，但如果步长太大，新策略可能和旧策略差异很大，性能突然崩掉。

策略学习比监督学习更敏感，因为策略一变，采样分布也会变。一步更新过大，后面收集到的数据分布也可能完全不同。

### 7.2 Trust Region 思想

TRPO 的思想是：

> 策略可以改进，但每次不要离旧策略太远。

用 KL 散度衡量新旧策略差异：

$$
D_{\mathrm{KL}}(\pi_{\theta_{\text{old}}}\|\pi_\theta)
$$

约束：

$$
D_{\mathrm{KL}}(\pi_{\theta_{\text{old}}}\|\pi_\theta)\le \delta
$$

### 7.3 TRPO 替代目标

TRPO 使用重要性采样比值：

$$
r_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
$$

替代目标：

$$
L(\theta)=
\mathbb E_t[r_t(\theta)\hat A_t]
$$

优化问题：

$$
\max_\theta
\mathbb E_t
\left[
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
\hat A_t
\right]
$$

subject to：

$$
\mathbb E_t
\left[
D_{\mathrm{KL}}
(\pi_{\theta_{\text{old}}}(\cdot\mid s_t)
\|
\pi_\theta(\cdot\mid s_t))
\right]\le \delta
$$

### 7.4 TRPO 与普通策略梯度

| 对比维度 | 普通策略梯度 | TRPO |
|---|---|---|
| 更新依据 | 梯度方向 | 替代目标 + KL 约束 |
| 是否限制新旧策略距离 | 否 | 是 |
| 稳定性 | 对学习率敏感 | 更稳定 |
| 核心思想 | 往提升回报的方向走 | 在可信范围内提升回报 |

---

## 8. 连续控制：DPG 与连续随机策略

### 8.1 离散动作与连续动作

离散动作空间：

$$
\mathcal A=\{a_1,a_2,\ldots,a_m\}
$$

DQN 可以输出每个动作的 Q 值，再取最大：

$$
a^*=\arg\max_aQ(s,a)
$$

连续动作空间：

$$
\mathcal A\subseteq\mathbb R^d
$$

例如机械臂力矩、车辆转向角、机器人关节速度。

如果把每一维离散成 $k$ 个取值，$d$ 维动作数量是：

$$
k^d
$$

维度稍高就会爆炸。因此连续控制通常直接学习 actor 输出动作。

### 8.2 DPG：确定性策略梯度

DPG 使用确定性策略：

$$
a=\mu(s;\theta)
$$

Critic 估计动作价值：

$$
q(s,a;w)\approx Q^\mu(s,a)
$$

Critic 的 TD target：

$$
y_t=r_t+\gamma q(s_{t+1},\mu(s_{t+1};\theta);w)
$$

Critic 更新：

$$
w\leftarrow w-\alpha
\left[q(s_t,a_t;w)-y_t\right]
\nabla_wq(s_t,a_t;w)
$$

Actor 的目标是让 Critic 给自己的动作更高评分：

$$
\max_\theta q(s,\mu(s;\theta);w)
$$

确定性策略梯度由链式法则得到：

$$
\nabla_\theta J
\approx
\nabla_a q(s,a;w)|_{a=\mu(s;\theta)}
\nabla_\theta \mu(s;\theta)
$$

直觉：

> Critic 告诉 Actor：动作往哪个方向微调，Q 值会上升。Actor 再根据这个方向调整自己的输出。

### 8.3 DPG 中的目标网络

DPG 也使用目标 actor 和目标 critic：

$$
\mu(s;\theta^-),\quad q(s,a;w^-)
$$

TD target：

$$
y_t=r_t+\gamma q(s_{t+1},\mu(s_{t+1};\theta^-);w^-)
$$

软更新：

$$
w^-\leftarrow\tau w+(1-\tau)w^-
$$

$$
\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-
$$

这与 DQN 的 Target Network 是同一类稳定化思想。

### 8.4 连续随机策略

连续随机策略不直接输出一个动作，而是输出一个分布。常见选择是高斯分布：

$$
a\sim\mathcal N(\mu(s;\theta),\Sigma(s;\theta))
$$

网络输出：

$$
\mu(s;\theta),\quad \Sigma(s;\theta)
$$

实际中常用对角协方差：

$$
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_d^2)
$$

为保证标准差为正，通常输出 $\log\sigma$，再取指数：

$$
\sigma=\exp(\ell)
$$

连续随机策略仍然使用策略梯度：

$$
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\nabla_\theta\log\pi(a_t\mid s_t;\theta)
Q^\pi(s_t,a_t)
\right]
$$

### 8.5 确定性策略 vs 随机策略

| 对比维度 | 确定性策略 | 随机策略 |
|---|---|---|
| 形式 | $a=\mu(s)$ | $a\sim\pi(\cdot\mid s)$ |
| 输出 | 单个动作 | 动作分布 |
| 探索 | 通常额外加噪声 | 天然通过采样探索 |
| 代表 | DPG | 连续随机策略、策略梯度 |
| 适合直觉 | 动作需要精确控制 | 需要保持探索或表达不确定性 |

---

## 9. AlphaGo：策略、价值与搜索的结合

AlphaGo 是深度学习、强化学习和搜索结合的综合案例。它不只是一个单一算法，而是一套决策系统。

围棋建模：

- 状态 $s$：棋盘局面。
- 动作 $a$：合法落子位置。
- 奖励：终局胜负。
- 策略 $\pi(a\mid s)$：每个落点的概率。
- 价值 $V(s)$：当前局面最终获胜概率。

### 9.1 策略网络

策略网络输出：

$$
\pi(a\mid s;\theta)
$$

早期 AlphaGo 先用人类棋谱做行为克隆：

$$
\max_\theta\sum_{(s,a)\in D}\log\pi(a\mid s;\theta)
$$

这相当于监督学习：给定局面，预测高手落子。

之后通过自我对弈和策略梯度继续训练。若一局胜负为 $z\in\{+1,-1\}$：

$$
\nabla_\theta J(\theta)
\approx
\sum_t\nabla_\theta\log\pi(a_t\mid s_t;\theta)z
$$

胜局动作概率提高，败局动作概率降低。

### 9.2 价值网络

价值网络估计当前局面最终获胜概率：

$$
v(s;w)\approx V^\pi(s)=\mathbb E[z\mid s]
$$

训练目标：

$$
L(w)=\frac{1}{2}(v(s;w)-z)^2
$$

### 9.3 MCTS(**蒙特卡洛树搜索**)

MCTS 的四步：

1. Selection：从根节点沿当前最有潜力的分支向下选择。
2. Expansion：扩展未充分访问的节点。
3. Evaluation：用 rollout 或价值网络评估叶节点。
4. Backup：把评估结果回传，更新路径上节点的访问次数和价值估计。

常见评分思想：

$$
\text{score}(s,a)=Q(s,a)+U(s,a)
$$

$Q$ 表示当前价值估计，$U$ 表示探索项。

### 9.4 AlphaGo Zero 的闭环

AlphaGo Zero 不依赖人类棋谱，而是自我博弈：

1. 当前网络指导 MCTS。
2. MCTS 产生更强的搜索策略 $\pi_{\text{MCTS}}$。
3. 自我对弈得到胜负 $z$。
4. 用 $(s,\pi_{\text{MCTS}},z)$ 训练新网络。

联合损失：

$$
L=(z-v(s))^2-\pi_{\text{MCTS}}^\top\log p(s)+c\|\theta\|^2
$$

其中 $p(s)$ 是网络输出的动作概率，$v(s)$ 是价值输出。

AlphaGo 的分工可以记为：

| 模块 | 作用 |
|---|---|
| 策略网络 | 给出直觉上的候选动作 |
| 价值网络 | 判断局面好坏 |
| MCTS | 往后多想几步，平衡探索与利用 |
| 自我对弈 | 生成越来越强的数据 |

---

## 10. 多智能体强化学习：非平稳性与 CTDE

### 10.1 多智能体设定

多智能体强化学习中有 $n$ 个智能体。第 $i$ 个智能体有：

- 观测：$o_i$
- 动作：$a_i$
- 奖励：$r_i$
- 策略：$\pi_i(a_i\mid o_i;\theta_i)$

联合动作：

$$
\mathbf a=(a_1,a_2,\ldots,a_n)
$$

联合观测：

$$
\mathbf o=(o_1,o_2,\ldots,o_n)
$$

第 $i$ 个智能体的回报：

$$
U_i=\sum_{t=0}^{\infty}\gamma^tr_{i,t}
$$

动作价值函数可能依赖联合动作：

$$
Q_i^\pi(s,a_1,\ldots,a_n)
$$

### 10.2 合作、竞争与混合关系

完全合作：

$$
r_1=r_2=\cdots=r_n
$$

所有智能体共享团队目标。

完全竞争的二人零和：

$$
r_1=-r_2
$$

混合合作-竞争：部分目标一致，部分目标冲突。

### 10.3 MARL 的核心困难：非平稳性

单智能体强化学习通常假设环境相对固定。但在多智能体中，其他智能体也在学习：

$$
\pi_j(a_j\mid o_j;\theta_j)
$$

对智能体 $i$ 来说，其他智能体的策略变化会改变环境动态。因此同样的状态动作，后续结果可能因为其他智能体变了而变化。

这就是多智能体中的非平稳性。

如果每个智能体独立使用单智能体策略梯度：

$$
\nabla_{\theta_i}J_i
=
\mathbb E
\left[
\nabla_{\theta_i}\log\pi_i(a_i\mid o_i;\theta_i)Q_i
\right]
$$

由于其他智能体也在更新，$Q_i$ 的目标分布不断变化，训练容易不稳定。

### 10.4 去中心化、中心化与 CTDE

完全去中心化：

$$
\pi_i(a_i\mid o_i;\theta_i)
$$

每个智能体只看自己的观测，独立训练和执行。

优点：执行简单，不需要通信。  
缺点：训练时看不到全局信息，非平稳性严重。

完全中心化：

$$
\pi_i(a_i\mid \mathbf o;\theta_i)
$$

critic 可看：

$$
q_i(\mathbf o,\mathbf a;w_i)
$$

优点：训练信息充分。  
缺点：执行时通信成本高，实时性差。

中心化训练 + 去中心化执行（CTDE）：

训练时 critic 使用全局信息：

$$
q_i(\mathbf o,\mathbf a;w_i)
$$

执行时 actor 只用本地观测：

$$
a_i\sim\pi_i(\cdot\mid o_i;\theta_i)
$$

直觉：

> 训练时开卷，执行时闭卷。

### 10.5 参数共享

如果智能体同质，可以共享策略参数：

$$
\pi_i(a_i\mid o_i;\theta)=\pi(a_i\mid o_i;\theta)
$$

好处：

- 减少参数量。
- 提高样本效率。
- 让多个智能体学到相似行为模式。

但如果智能体角色不同，强行共享参数会限制表达能力。

---

## 11. 方法关系图

```text
深度强化学习
├── 基础建模
│   ├── 状态 / 动作 / 奖励 / 策略
│   ├── Return / Discount
│   └── V / Q / Advantage
├── 价值函数方法
│   ├── TD Learning
│   ├── Sarsa：on-policy
│   ├── Q-Learning：off-policy
│   └── DQN
│       ├── Experience Replay：样本效率与去相关
│       ├── Target Network：稳定 TD target
│       ├── Double DQN：缓解高估
│       └── Dueling DQN：分离 V 与 A
├── 策略梯度方法
│   ├── Policy Gradient
│   ├── REINFORCE
│   ├── Baseline / Advantage
│   └── TRPO：限制策略更新幅度
├── Actor-Critic
│   ├── REINFORCE with Baseline
│   ├── A2C
│   ├── DPG
│   └── 连续随机策略
├── 搜索结合
│   └── AlphaGo / AlphaGo Zero / MCTS
└── 多智能体强化学习
    ├── 合作 / 竞争 / 混合
    ├── 非平稳性
    ├── 去中心化 / 中心化
    └── CTDE / 参数共享
```

---

## 12. 核心对比表

### 12.1 Value-Based vs Policy-Based vs Actor-Critic

| 方法族 | 学什么 | 如何决策 | 优点 | 难点 |
|---|---|---|---|---|
| Value-Based | $Q(s,a)$ 或 $V(s)$ | 由价值函数取贪心动作 | 适合离散动作，目标清晰 | 连续动作困难，策略表达间接 |
| Policy-Based | $\pi(a\mid s)$ | 直接采样或输出动作 | 适合连续动作和随机策略 | 方差大，样本效率低 |
| Actor-Critic | Actor 学策略，Critic 学价值 | Actor 行动，Critic 指导更新 | 兼具灵活性和较低方差 | 训练耦合，稳定性要求高 |

### 12.2 TD vs Monte Carlo

| 对比维度 | TD | Monte Carlo |
|---|---|---|
| Target | 即时奖励 + 未来价值估计 | 完整采样回报 |
| 是否等 episode 结束 | 不需要 | 需要 |
| 是否 bootstrapping | 是 | 否 |
| 方差 | 较小 | 较大 |
| 偏差 | 较大 | 较小 |

### 12.3 Sarsa vs Q-Learning

| 对比维度 | Sarsa | Q-Learning |
|---|---|---|
| 策略类型 | On-policy | Off-policy |
| 下一步价值 | $Q(s_{t+1},a_{t+1})$ | $\max_aQ(s_{t+1},a)$ |
| 是否考虑探索风险 | 是 | 不直接考虑 |
| 行为倾向 | 保守 | 激进 |
| 常见用途 | 真实环境、风险敏感任务 | 游戏、仿真、大量试错任务 |

### 12.4 DQN、Double DQN、Dueling DQN

| 方法 | 核心变化 | 解决问题 |
|---|---|---|
| DQN | 用神经网络近似 Q | 大状态空间 |
| Double DQN | 选动作和评估动作分离 | Q 值高估 |
| Dueling DQN | 分离 $V(s)$ 与 $A(s,a)$ | 状态价值和动作优势混在一起 |

### 12.5 REINFORCE vs A2C

| 对比维度 | REINFORCE | A2C |
|---|---|---|
| 更新信号 | 完整 return | TD advantage |
| 是否有 Critic | 原始版没有，baseline 版有价值网络 | 有 |
| 是否 bootstrapping | 否 | 是 |
| 方差 | 大 | 小 |
| 偏差 | 小 | 较大 |
| 更新速度 | 慢 | 快 |

### 12.6 确定性策略 vs 随机策略

| 对比维度 | 确定性策略 | 随机策略 |
|---|---|---|
| 表达 | $a=\mu(s)$ | $a\sim\pi(\cdot\mid s)$ |
| 探索 | 需要额外噪声 | 天然采样探索 |
| 连续控制 | 常见 | 常见 |
| 策略梯度 | 通过 $\nabla_aQ\nabla_\theta\mu$ | 通过 $\nabla_\theta\log\pi$ |

### 12.7 去中心化、中心化与 CTDE

| 架构 | 训练信息 | 执行信息 | 优点 | 缺点 |
|---|---|---|---|---|
| 完全去中心化 | 本地观测 | 本地观测 | 简单、通信少 | 训练不稳定 |
| 完全中心化 | 全局信息 | 全局信息 | 信息充分 | 执行成本高 |
| CTDE | 全局 critic | 本地 actor | 训练稳定、执行灵活 | 训练系统更复杂 |

---

## 13. 公式清单

策略：

$$
\pi(a\mid s)=\mathbb P(A=a\mid S=s)
$$

折扣回报：

$$
U_t=R_t+\gamma R_{t+1}+\gamma^2R_{t+2}+\cdots
$$

状态价值：

$$
V^\pi(s)=\mathbb E_\pi[U_t\mid S_t=s]
$$

动作价值：

$$
Q^\pi(s,a)=\mathbb E_\pi[U_t\mid S_t=s,A_t=a]
$$

优势函数：

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

Sarsa target：

$$
y_t=r_t+\gamma Q(s_{t+1},a_{t+1})
$$

Q-Learning target：

$$
y_t=r_t+\gamma\max_aQ(s_{t+1},a)
$$

DQN loss：

$$
L(w)=\frac{1}{2}
\left[Q(s_t,a_t;w)-y_t\right]^2
$$

Double DQN：

$$
a^*=\arg\max_aQ(s_{t+1},a;w)
$$

$$
y_t=r_t+\gamma Q(s_{t+1},a^*;w^-)
$$

Dueling DQN：

$$
Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal A|}\sum_{a'}A(s,a')
$$

策略梯度：

$$
\nabla_\theta J(\theta)
=
\mathbb E_\pi
\left[
\nabla_\theta\log\pi(a_t\mid s_t;\theta)
Q^\pi(s_t,a_t)
\right]
$$

带 baseline 的策略梯度：

$$
\nabla_\theta J(\theta)
=
\mathbb E_\pi
\left[
\nabla_\theta\log\pi(a_t\mid s_t;\theta)
\left(Q^\pi(s_t,a_t)-b(s_t)\right)
\right]
$$

A2C advantage：

$$
\hat A_t=r_t+\gamma v(s_{t+1};w)-v(s_t;w)
$$

多步 TD target：

$$
y_t^{(n)}
=r_t+\gamma r_{t+1}+\cdots+\gamma^{n-1}r_{t+n-1}
+\gamma^n v(s_{t+n};w)
$$

TRPO 目标：

$$
\max_\theta
\mathbb E_t
\left[
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
\hat A_t
\right]
$$

约束：

$$
\mathbb E_t[
D_{\mathrm{KL}}(\pi_{\theta_{\text{old}}}(\cdot\mid s_t)\|\pi_\theta(\cdot\mid s_t))
]\le \delta
$$

DPG：

$$
\nabla_\theta J
\approx
\nabla_a q(s,a;w)|_{a=\mu(s;\theta)}
\nabla_\theta\mu(s;\theta)
$$

连续随机策略：

$$
a\sim\mathcal N(\mu(s;\theta),\Sigma(s;\theta))
$$

CTDE critic：

$$
q_i(\mathbf o,\mathbf a;w_i)
$$

去中心化 actor：

$$
a_i\sim\pi_i(\cdot\mid o_i;\theta_i)
$$

---

## 14. 复习提纲

### 14.1 第一遍复习：抓主线

1. 先理解状态、动作、奖励、策略、回报、价值函数。
2. 再理解 Bellman、TD、Monte Carlo、bootstrapping。
3. 然后学值函数控制：Sarsa、Q-Learning、DQN。
4. 接着学 DQN 改进：Replay、Target Network、Double、Dueling。
5. 再转向策略梯度：Policy Gradient、REINFORCE、Baseline。
6. 然后用 Actor-Critic 把策略和值函数接起来。
7. 最后看连续控制、多智能体和 AlphaGo 综合案例。

### 14.2 第二遍复习：抓对比

重点回答这些问题：

- Sarsa 和 Q-Learning 的 target 差在哪？
- on-policy 和 off-policy 的本质区别是什么？
- TD 和 Monte Carlo 的偏差方差如何权衡？
- DQN 为什么需要 replay buffer 和 target network？
- Double DQN 为什么能缓解高估？
- Baseline 为什么不改变策略梯度期望？
- A2C 相比 REINFORCE 解决了什么问题，又引入了什么偏差？
- 连续动作为什么不适合直接用 DQN？
- CTDE 为什么适合多智能体？

### 14.3 第三遍复习：抓公式直觉

每看到一个公式，问自己：

- 这个公式是在构造 target，还是在更新参数？
- 里面有没有 bootstrapping？
- 里面有没有 sampling？
- 里面有没有 function approximation？
- 这个公式的随机变量来自策略、环境，还是 replay buffer？

---

## 15. 常见面试/考试问题

### 15.1 什么是强化学习中的 bootstrapping？

Bootstrapping 是用当前价值函数的估计来构造新的训练目标。例如：

$$
y_t=r_t+\gamma V(s_{t+1})
$$

其中 $V(s_{t+1})$ 是模型自己的估计。它能让算法及时更新、降低方差，但也可能传播估计偏差。

### 15.2 On-policy 和 off-policy 的本质区别是什么？

On-policy 学习当前行为策略本身的价值，例如 Sarsa 用实际采样的 $a_{t+1}$ 构造 target。  
Off-policy 行为策略和目标策略可以不同，例如 Q-Learning 可以用 $\epsilon$-greedy 探索，但 target 使用贪心动作的价值。

### 15.3 为什么 Q-Learning 比 Sarsa 更激进？

因为 Q-Learning 的 target 是：

$$
r_t+\gamma\max_aQ(s_{t+1},a)
$$

它假设未来总能选择当前最优动作，不把探索失误直接算进 target。Sarsa 使用实际采样的下一动作，会把探索风险纳入价值估计。

### 15.4 DQN 为什么需要 Experience Replay？

因为在线采样得到的 transition 高度相关，而且每条经验只用一次样本效率低。Replay buffer 可以随机抽样、重复使用经验，使训练更接近监督学习中的 mini-batch SGD。

### 15.5 Target Network 解决什么问题？

它解决 TD target 随在线网络快速变化而不稳定的问题。目标网络更新较慢，用它计算 target 可以让学习目标更稳定。

### 15.6 Double DQN 为什么能缓解高估？

普通 DQN 对带噪声的 Q 估计取最大值，容易高估。Double DQN 用在线网络选动作，用目标网络评估该动作，把选择和评价拆开，从而减少同一噪声被 $\max$ 放大的问题。

### 15.7 Baseline 为什么不改变策略梯度期望？

因为 baseline 不依赖动作：

$$
\mathbb E_{a\sim\pi}
[\nabla_\theta\log\pi(a\mid s)b(s)]
=b(s)\nabla_\theta\sum_a\pi(a\mid s)=0
$$

所以它只改变方差，不改变期望方向。

### 15.8 A2C 相比 REINFORCE 改进了什么？

REINFORCE 使用完整 return，方差大且要等 episode 结束。A2C 使用 critic 构造一步 TD advantage，可以更及时更新，方差更小。但因为用了 bootstrapping，会引入一定偏差。

### 15.9 连续控制为什么常用 Actor-Critic？

连续动作空间无法枚举所有动作来取 $\arg\max_aQ(s,a)$。Actor 可以直接输出连续动作，Critic 评价动作好坏，并通过梯度指导 Actor 改进。

### 15.10 多智能体为什么比单智能体难？

因为其他智能体也在学习。对某个智能体来说，环境的一部分会随训练变化，导致非平稳性。CTDE 通过训练时使用全局 critic、执行时使用本地 actor，在稳定训练和低通信执行之间做折中。

---

## 16. 一句话记忆

- 强化学习：通过交互数据学习长期回报最大化的决策。
- $V(s)$：这个状态本身有多好。
- $Q(s,a)$：这个状态下做这个动作有多好。
- $A(s,a)$：这个动作比状态平均水平好多少。
- TD：一步真实奖励加下一状态估计。
- Monte Carlo：等完整回报。
- Bootstrapping：用估计更新估计。
- Sarsa：我怎么做，我就怎么学。
- Q-Learning：我不一定这么做，但我朝最优学。
- DQN：用神经网络做 Q-Learning。
- Replay Buffer：把经验存起来、打乱、重复用。
- Target Network：让 target 慢一点变。
- Double DQN：选和评拆开，减少高估。
- Dueling DQN：分开学状态价值和动作优势。
- Policy Gradient：好动作提高概率，坏动作降低概率。
- Baseline：给动作好坏找参照线。
- Actor-Critic：Actor 行动，Critic 评价。
- A2C：用 TD advantage 更新 Actor。
- TRPO：策略别一步改太猛。
- DPG：连续动作中让 Critic 告诉 Actor 动作往哪调。
- AlphaGo：策略、价值、搜索、自我对弈的结合。
- MARL：难点是其他智能体也在变。
- CTDE：训练时看全局，执行时看本地。

