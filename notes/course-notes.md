# 王树森《深度强化学习（DRL）》PPT 顺序学习笔记

> 视频链接：<https://www.bilibili.com/video/BV12o4y197US>  
> 课程资料：<https://github.com/wangshusen/DRL>  
> 整理日期：2026-07-07  
> 整理说明：本版按照 `wangshusen/DRL` 仓库 `Slides/` 中 PPT/PDF 的知识点顺序重排，并补充核心公式。B 站接口未提供字幕，因此本笔记以公开幻灯片为主线，结合课程中文讲义对公式符号做可读化整理。

## 目录

1. `1_Basics_1` Reinforcement Learning Basics
2. `1_Basics_2` Value-Based Reinforcement Learning
3. `1_Basics_3` Policy-Based Reinforcement Learning
4. `1_Basics_4` Actor-Critic Methods
5. `1_Basics_5` AlphaGo
6. `2_TD_1` Sarsa
7. `2_TD_2` Q-Learning
8. `2_TD_3` Multi-Step TD Target
9. `3_DQN_1` Experience Replay
10. `3_DQN_2` Target Network & Double DQN
11. `3_DQN_3` Dueling Network
12. `4_Policy_1` Policy Gradient with Baseline
13. `4_Policy_2` REINFORCE with Baseline
14. `4_Policy_3` Advantage Actor-Critic (A2C)
15. `4_Policy_4` REINFORCE versus A2C
16. `5_Policy_1` Trust Region Policy Optimization (TRPO)
17. `6_Continuous_1` Discrete VS Continuous Control
18. `6_Continuous_2` Deterministic Policy Gradient (DPG)
19. `6_Continuous_3` Stochastic Policy for Continuous Control
20. `7_MARL_1` Multi-Agent Reinforcement Learning: Basics
21. `7_MARL_2` Multi-Agent Reinforcement Learning: Centralized VS Decentralized

---

## 1. Reinforcement Learning Basics

### 1.1 概率基础：随机变量、PDF、PMF、期望

**新手理解：** 强化学习里很多东西都“不确定”：同一个状态下，智能体可能随机选动作；同一个动作也可能导致不同结果。因此在正式讲算法前，PPT 先补概率论。你可以把随机变量理解为“结果还没发生前的占位符”，PDF/PMF 是“每种结果有多可能发生”，期望是“长期平均下来大概是多少”。

幻灯片先从概率论进入，因为强化学习中的状态、动作、奖励、回报都可能是随机变量。

随机变量用大写字母表示，例如 $X$；一次观测到的具体值用小写字母表示，例如 $x$。

连续随机变量用概率密度函数（PDF）描述。若 $X$ 的定义域为 $\mathcal X$，则：

$$
\int_{\mathcal X} p(x)\,dx = 1
$$

离散随机变量用概率质量函数（PMF）描述：

$$
\sum_{x \in \mathcal X} p(x) = 1
$$

对函数 $f(X)$，连续情形的期望为：

$$
\mathbb E[f(X)] = \int_{\mathcal X} p(x) f(x)\,dx
$$

离散情形的期望为：

$$
\mathbb E[f(X)] = \sum_{x \in \mathcal X} p(x) f(x)
$$

幻灯片中的随机抽样例子强调：抽样结果本身是随机的，但大量样本的频率会接近真实概率。

### 1.2 强化学习术语：状态、动作、策略

**新手理解：** 强化学习最核心的三件事是“我在哪里”“我能做什么”“我该怎么选”。状态回答“我在哪里”，动作回答“我能做什么”，策略回答“我该怎么选”。后面所有算法，本质上都在学习一个更好的策略，或者学习一个能间接推出好策略的价值函数。

状态（state）记作 $s$ 或 $S_t$，表示智能体当前观察到的环境信息。

动作（action）记作 $a$ 或 $A_t$，表示智能体在某个状态下可以做出的选择。

策略（policy）描述在状态 $s$ 下如何选择动作。随机策略写作：

$$
\pi(a \mid s) = \mathbb P(A=a \mid S=s)
$$

例如：

$$
\pi(\text{left}\mid s)=0.2,\quad
\pi(\text{right}\mid s)=0.1,\quad
\pi(\text{up}\mid s)=0.7
$$

随机策略输出动作概率分布；确定策略直接输出动作：

$$
a = \mu(s)
$$

### 1.3 奖励与状态转移

**新手理解：** 奖励是环境给智能体的反馈，像游戏分数一样告诉它“刚才这步好不好”。状态转移则描述“做完动作后世界怎么变”。强化学习难就难在：奖励可能延迟出现，状态转移也可能带随机性，所以智能体不能只看眼前一步。

奖励（reward）记作 $R_t$ 或 $r_t$，表示环境给智能体的即时反馈。例如吃金币得到 $+1$，碰到障碍可能得到负奖励。

状态转移函数描述环境如何从当前状态进入下一状态：

$$
p(s' \mid s,a) = \mathbb P(S_{t+1}=s' \mid S_t=s, A_t=a)
$$

强化学习有两个主要随机性来源：

1. 动作随机性：策略 $\pi(a\mid s)$ 可能随机采样动作。
2. 状态随机性：即使动作相同，环境也可能随机转移到不同状态。

### 1.4 智能体-环境交互

一轮交互可以写成：

$$
S_t \rightarrow A_t \rightarrow R_t, S_{t+1}
$$

完整轨迹可以表示为：

$$
\tau = (S_1,A_1,R_1,S_2,A_2,R_2,\ldots)
$$

智能体的目标不是单步奖励最大，而是长期回报最大。

### 1.5 Return 与 Discounted Return

**新手理解：** Return 是“从现在开始一直往后能拿到的总收益”。折扣回报是在说：未来的奖励也重要，但越远的未来越不确定，所以用 $\gamma$ 打折。它让智能体既考虑长期目标，又不会无限放大遥远未来。

从时刻 $t$ 开始的回报为：

$$
U_t = R_t + R_{t+1} + R_{t+2} + \cdots
$$

折扣回报为：

$$
U_t = R_t + \gamma R_{t+1} + \gamma^2 R_{t+2} + \gamma^3 R_{t+3} + \cdots
$$

也可以递归写成：

$$
U_t = R_t + \gamma U_{t+1}
$$

其中 $\gamma \in [0,1]$ 是折扣因子：

- $\gamma$ 越小，越看重短期奖励。
- $\gamma$ 越接近 1，越看重长期奖励。
- 折扣也能避免无限时长任务的累计回报发散。

### 1.6 回报的随机性

即使当前状态和动作固定，未来的动作选择与状态转移仍可能随机，所以回报 $U_t$ 是随机变量。价值函数正是对未来随机回报取期望。

### 1.7 Action-Value Function

**新手理解：** 动作价值函数 $Q^\pi(s,a)$ 可以理解为“在状态 $s$ 先做动作 $a$，之后按策略 $\pi$ 玩下去，平均能赚多少”。它回答的是“这个动作在这个状态下值不值得做”。

动作价值函数定义为：

$$
Q^\pi(s,a)=\mathbb E_\pi[U_t \mid S_t=s,A_t=a]
$$

含义：在状态 $s$ 采取动作 $a$，之后遵循策略 $\pi$，预期能得到多少折扣回报。

### 1.8 State-Value Function

**新手理解：** 状态价值函数 $V^\pi(s)$ 不关心你第一步具体做哪个动作，而是问“身处状态 $s$ 本身有多好”。如果 $V(s)$ 很高，说明从这个状态开始通常前景不错。

状态价值函数定义为：

$$
V^\pi(s)=\mathbb E_\pi[U_t \mid S_t=s]
$$

它也可以由动作价值函数加权得到：

$$
V^\pi(s)=\sum_{a\in\mathcal A}\pi(a\mid s)Q^\pi(s,a)
$$

### 1.9 实验环境与评估

幻灯片以 OpenAI Gym/游戏环境为例说明强化学习实验流程：

1. 初始化环境并得到初始状态。
2. 智能体根据策略选择动作。
3. 环境返回奖励与下一状态。
4. 不断循环，直到 episode 结束。
5. 用平均回报评估策略表现。

---

## 2. Value-Based Reinforcement Learning

### 2.1 价值学习主线

**新手理解：** 价值学习的思路不是直接告诉智能体“每个状态该做什么”，而是先学会评价每个动作有多好。评价准确以后，智能体只要选评分最高的动作即可。因此价值学习像是先训练一个“打分器”，再用打分器做决策。

价值学习不直接学习策略，而是学习动作价值函数 $Q(s,a)$。有了 $Q$ 后，用贪心策略选动作：

$$
a^*(s)=\arg\max_{a\in\mathcal A}Q(s,a)
$$

最优动作价值函数定义为：

$$
Q^*(s,a)=\max_\pi Q^\pi(s,a)
$$

### 2.2 Deep Q-Network (DQN)

**新手理解：** DQN 是“用深度神经网络来估计 Q 值”的方法。传统 Q-learning 可以把每个状态-动作对写进表格，但游戏画面、机器人传感器这类状态太多，表格放不下。DQN 的原理就是：让神经网络输入状态，输出每个动作的预计长期收益，然后选择 Q 值最大的动作。

当状态空间巨大时，无法用表格保存每个 $(s,a)$ 的价值，因此用神经网络近似：

$$
Q(s,a;w) \approx Q^*(s,a)
$$

对于离散动作空间，DQN 通常输入状态 $s$，输出每个动作的 Q 值：

$$
[Q(s,a_1;w), Q(s,a_2;w), \ldots, Q(s,a_m;w)]
$$

动作选择：

$$
a_t = \arg\max_a Q(s_t,a;w)
$$

### 2.3 Temporal Difference (TD) Learning

**新手理解：** TD learning 是强化学习里最重要的更新思想之一。它不等整局游戏结束才学习，而是每走一步就用“当前奖励 + 下一状态的估计价值”来修正当前估计。它像边走边改导航预估：走了一段路后，就用新位置的预计剩余时间来修正出发时的估计。

TD 学习的核心思想是：用“一步真实奖励 + 下一状态的估计价值”构造目标。

对状态价值函数：

$$
y_t = r_t + \gamma V(s_{t+1})
$$

TD error：

$$
\delta_t = V(s_t) - y_t
$$

若用平方损失：

$$
L = \frac{1}{2}\delta_t^2
$$

### 2.4 TD Learning for DQN

DQN 的 TD target 为：

$$
y_t = r_t + \gamma \max_a Q(s_{t+1},a;w)
$$

TD error：

$$
\delta_t = Q(s_t,a_t;w)-y_t
$$

损失函数：

$$
L(w)=\frac{1}{2}\left[Q(s_t,a_t;w)-y_t\right]^2
$$

梯度下降更新：

$$
w \leftarrow w-\alpha\,\delta_t\,\nabla_w Q(s_t,a_t;w)
$$

### 2.5 DQN 训练流程

1. 用当前 DQN 控制智能体采样 transition：

$$
(s_t,a_t,r_t,s_{t+1})
$$

2. 计算 TD target：

$$
y_t = r_t + \gamma \max_a Q(s_{t+1},a;w)
$$

3. 计算 TD error：

$$
\delta_t = Q(s_t,a_t;w)-y_t
$$

4. 反向传播更新参数 $w$。

---

## 3. Policy-Based Reinforcement Learning

### 3.1 直接学习策略函数

**新手理解：** 策略学习和价值学习不同，它不先学习“每个动作值多少钱”，而是直接学习“应该以多大概率选择每个动作”。这很适合连续动作或需要随机探索的任务，比如机器人手臂输出一个连续角度。

策略学习直接近似策略函数：

$$
\pi(a\mid s;\theta) \approx \pi(a\mid s)
$$

对于离散动作空间，策略网络输入状态 $s$，输出动作概率分布：

$$
\sum_{a\in\mathcal A}\pi(a\mid s;\theta)=1
$$

常用 softmax 输出层保证概率非负且和为 1。

### 3.2 策略学习目标函数

目标是最大化期望回报：

$$
J(\theta)=\mathbb E_{\tau\sim \pi_\theta}[R(\tau)]
$$

其中轨迹回报可写为：

$$
R(\tau)=\sum_{t=0}^{T}\gamma^t r_t
$$

### 3.3 Policy Gradient

**新手理解：** Policy Gradient 是“告诉策略网络往哪个方向改参数”的方法。如果某个动作之后结果好，就让这个动作以后更容易被选到；如果结果差，就降低它的概率。公式里的 $\nabla_\theta \log \pi(a\mid s;\theta)$ 描述“怎样改参数会增加这次动作的概率”。

策略梯度方法直接估计：

$$
\nabla_\theta J(\theta)
$$

并做梯度上升：

$$
\theta \leftarrow \theta + \beta \nabla_\theta J(\theta)
$$

策略梯度定理的常见形式：

$$
\nabla_\theta J(\theta)
=\mathbb E_\pi\left[\nabla_\theta \log \pi(a_t\mid s_t;\theta)\,Q^\pi(s_t,a_t)\right]
$$

直觉：

- 若某动作带来高价值，则增大该动作概率。
- 若某动作带来低价值，则减小该动作概率。
- $\nabla_\theta \log \pi(a_t\mid s_t;\theta)$ 告诉模型如何改变该动作概率。

### 3.4 Monte Carlo 近似策略梯度

若不知道 $Q^\pi(s_t,a_t)$，可以用实际采样回报 $U_t$ 近似：

$$
\nabla_\theta J(\theta)
\approx
\sum_t \nabla_\theta \log \pi(a_t\mid s_t;\theta)U_t
$$

这就是 REINFORCE 的基础。

### 3.5 策略梯度算法

1. 用当前策略 $\pi(a\mid s;\theta)$ 采样轨迹。
2. 计算每个时间步的回报 $U_t$。
3. 估计策略梯度：

$$
g=\sum_t \nabla_\theta \log \pi(a_t\mid s_t;\theta)U_t
$$

4. 更新策略网络：

$$
\theta \leftarrow \theta+\beta g
$$

---

## 4. Actor-Critic Methods

### 4.1 价值学习与策略学习的结合

**新手理解：** Actor-Critic 把两个角色分开：Actor 像演员，负责做动作；Critic 像评委，负责评价动作好不好。Actor 根据 Critic 的反馈改进策略。这样既保留了策略学习的灵活性，又利用价值学习降低训练噪声。

Actor-Critic 同时使用：

- Actor：策略网络 $\pi(a\mid s;\theta)$，控制智能体。
- Critic：价值网络 $q(s,a;w)$ 或 $V(s;w)$，评价 actor 的动作或状态。

它介于纯 value-based 与纯 policy-based 方法之间。

### 4.2 Critic：动作价值网络

**新手理解：** Critic 的任务不是直接控制智能体，而是给 Actor 的动作打分。打分越准确，Actor 越容易知道哪些动作应该增加概率，哪些动作应该减少概率。

Actor-Critic 幻灯片中使用动作价值网络：

$$
q(s,a;w)\approx Q^\pi(s,a)
$$

Critic 用 TD 学习更新：

$$
y_t=r_t+\gamma q(s_{t+1},a_{t+1};w)
$$

$$
\delta_t=q(s_t,a_t;w)-y_t
$$

$$
w\leftarrow w-\alpha \delta_t \nabla_w q(s_t,a_t;w)
$$

### 4.3 Actor：策略网络

Actor 更新使用策略梯度。若 critic 估计 $Q^\pi$，则：

$$
g_t=\nabla_\theta \log \pi(a_t\mid s_t;\theta)\,q(s_t,a_t;w)
$$

策略网络更新：

$$
\theta \leftarrow \theta+\beta g_t
$$

### 4.4 Actor-Critic 训练流程

下面按你截图中的 9 步来理解 Actor-Critic。这里的 Critic 是动作价值网络：

$$
q(s,a;w)\approx Q^\pi(s,a)
$$

Actor 是随机策略网络：

$$
\pi(a\mid s;\theta)
$$

其中：

- $s_t$：当前状态。
- $a_t$：当前真正执行的动作。
- $\tilde a_{t+1}$：在下一状态上“额外采样”的动作，只用于估计下一步价值，不真正执行。
- $r_t$：执行 $a_t$ 后环境给出的即时奖励。
- $w_t$：第 $t$ 步 Critic 的参数。
- $\theta_t$：第 $t$ 步 Actor 的参数。
- $\alpha$：Critic 的学习率。
- $\beta$：Actor 的学习率。
- $\gamma$：折扣因子。

#### Step 1：观察当前状态，并由 Actor 采样动作

智能体先观察当前状态 $s_t$，然后根据当前策略网络随机采样动作：

$$
a_t\sim \pi(\cdot\mid s_t;\theta_t)
$$

**含义：** Actor 不是直接输出“唯一正确动作”，而是输出动作概率分布。随机采样能保留探索能力，让智能体有机会尝试不同动作。

#### Step 2：执行动作，环境返回新状态和奖励

智能体真正执行 $a_t$。环境给出：

$$
s_{t+1},\quad r_t
$$

也就是新状态和即时奖励。

**含义：** 这一步是智能体和环境的真实交互。只有 $a_t$ 被执行，后面出现的 $\tilde a_{t+1}$ 只是为了计算 TD target。

#### Step 3：在下一状态采样一个“估计用动作”

在新状态 $s_{t+1}$ 上，用同一个当前策略再随机采样一个动作：

$$
\tilde a_{t+1}\sim \pi(\cdot\mid s_{t+1};\theta_t)
$$

注意：不要执行 $\tilde a_{t+1}$。

**为什么只采样不执行？**  
Critic 更新 $q(s_t,a_t;w)$ 时，需要估计“从 $s_{t+1}$ 继续按照当前策略行动，未来大概值多少”。所以采样 $\tilde a_{t+1}$ 只是为了构造下一步价值：

$$
q(s_{t+1},\tilde a_{t+1};w_t)
$$

真正执行 $\tilde a_{t+1}$ 会让环境再往前走一步，那就不是当前这次 TD 更新要做的事了。

#### Step 4：用 Critic 分别评估当前动作和下一步动作

当前动作价值：

$$
q_t=q(s_t,a_t;w_t)
$$

下一步动作价值：

$$
q_{t+1}=q(s_{t+1},\tilde a_{t+1};w_t)
$$

**含义：** $q_t$ 是 Critic 对“当前状态执行当前动作”的评分；$q_{t+1}$ 是 Critic 对“下一状态按当前策略继续走一步”的评分。

#### Step 5：计算 TD error

先构造 TD target：

$$
y_t=r_t+\gamma q_{t+1}
$$

截图中 TD error 定义为：

$$
\delta_t=q_t-(r_t+\gamma q_{t+1})
$$

也就是：

$$
\delta_t=q_t-y_t
$$

**含义：** TD error 衡量 Critic 当前估计 $q_t$ 和“更合理的目标” $y_t$ 之间差多少。

- 如果 $\delta_t>0$，说明 Critic 觉得当前动作太值钱，估高了。
- 如果 $\delta_t<0$，说明 Critic 觉得当前动作不够值钱，估低了。

#### Step 6：对 Critic 求梯度

只对当前估计 $q(s_t,a_t;w)$ 关于 $w$ 求导：

$$
d_{w,t}
=
\left.
\frac{\partial q(s_t,a_t;w)}{\partial w}
\right|_{w=w_t}
$$

**含义：** 这个梯度告诉我们：如果调整 Critic 参数 $w$，当前估计 $q(s_t,a_t;w)$ 会怎样变化。

实际 TD 学习常采用 semi-gradient 思想：把 target $r_t+\gamma q_{t+1}$ 暂时看作常数，主要推动当前估计 $q_t$ 靠近 target。

#### Step 7：更新 Critic，也就是更新价值网络

截图中的更新公式为：

$$
w_{t+1}=w_t-\alpha\cdot\delta_t\cdot d_{w,t}
$$

这等价于最小化平方 TD error：

$$
L(w)=\frac{1}{2}\delta_t^2
$$

**含义：**

- 若 $q_t$ 估高了，$\delta_t>0$，梯度下降会降低 $q_t$。
- 若 $q_t$ 估低了，$\delta_t<0$，梯度下降会提高 $q_t$。

所以 Critic 的目标是让：

$$
q(s_t,a_t;w)
\approx
r_t+\gamma q(s_{t+1},\tilde a_{t+1};w)
$$

#### Step 8：对 Actor 求策略梯度

对当前动作的 log-probability 关于策略参数 $\theta$ 求导：

$$
d_{\theta,t}
=
\left.
\frac{\partial \log \pi(a_t\mid s_t;\theta)}
{\partial \theta}
\right|_{\theta=\theta_t}
$$

**含义：** 这个梯度告诉我们：怎样调整 Actor 参数，才能提高“在状态 $s_t$ 选择动作 $a_t$”的概率。

为什么用 $\log \pi$？  
因为策略梯度定理中常出现：

$$
\nabla_\theta \log \pi(a_t\mid s_t;\theta)
$$

它能把“提高动作概率”转化成方便反向传播的梯度形式。

#### Step 9：更新 Actor，也就是更新策略网络

截图中的策略更新为：

$$
\theta_{t+1}
=
\theta_t+\beta\cdot q_t\cdot d_{\theta,t}
$$

展开看就是：

$$
\theta_{t+1}
=
\theta_t
+\beta\,
q(s_t,a_t;w_t)
\nabla_\theta\log \pi(a_t\mid s_t;\theta_t)
$$

**含义：** 如果 Critic 认为动作 $a_t$ 在状态 $s_t$ 下价值高，也就是 $q_t$ 大，那么 Actor 就更大幅度提高以后选到 $a_t$ 的概率；如果价值低，则提高幅度小，甚至在其他版本中会用 advantage 让概率下降。

#### 训练流程总览

一轮 Actor-Critic 更新可以概括为：

1. Actor 看见 $s_t$，采样并执行 $a_t$。
2. 环境返回 $r_t$ 和 $s_{t+1}$。
3. Actor 在 $s_{t+1}$ 上采样 $\tilde a_{t+1}$，但不执行。
4. Critic 计算 $q_t$ 和 $q_{t+1}$。
5. Critic 用 TD error 更新价值网络参数 $w$。
6. Actor 用 $q_t$ 作为动作好坏信号，更新策略网络参数 $\theta$。

#### 初学者容易混淆的点

1. $\tilde a_{t+1}$ 不是真正执行的动作，只是为了估计下一步价值。
2. Critic 更新的是 $w$，目标是让价值估计更准。
3. Actor 更新的是 $\theta$，目标是让高价值动作更容易被选中。
4. 截图中 Actor 更新使用 $q_t$；后续更常见的 A2C 会用 advantage 或 TD error 替代 $q_t$，目的是降低方差、提升训练稳定性。
5. Actor-Critic 的核心循环是：Actor 负责行动，Critic 负责评价，Actor 再根据评价改进。

---

## 5. AlphaGo

### 5.1 AlphaGo 的高层思想

**新手理解：** AlphaGo 可以看作强化学习的综合案例：策略网络负责“直觉上该下哪里”，价值网络负责“这个局面胜率多大”，MCTS 负责“往后多想几步”。三者结合后，既有神经网络的快速判断，也有搜索的精细推演。

AlphaGo 将深度学习、强化学习和搜索结合起来：

- 用策略网络预测高手或强策略倾向下在哪里。
- 用价值网络评估当前棋局胜率。
- 用蒙特卡洛树搜索（MCTS）在当前局面做前瞻搜索。

围棋的强化学习建模：

- 状态 $s$：棋盘局面。
- 动作 $a$：合法落子位置。
- 奖励：终局胜负。
- 策略 $\pi(a\mid s)$：当前局面下各落点概率。
- 状态价值 $V(s)$：当前局面的胜率。

### 5.2 策略网络

AlphaGo 的策略网络输出：

$$
\pi(a\mid s;\theta)
$$

早期 AlphaGo 先用人类棋谱做行为克隆（behavior cloning）：

$$
\max_\theta \sum_{(s,a)\in D}\log \pi(a\mid s;\theta)
$$

这相当于监督学习：给定棋盘状态，预测人类高手落子。

### 5.3 用策略梯度继续训练策略网络

行为克隆后，策略网络可通过自我对弈做强化学习。若一局胜负奖励为 $z\in\{+1,-1\}$，可用策略梯度更新：

$$
\nabla_\theta J(\theta)
\approx
\sum_t \nabla_\theta \log \pi(a_t\mid s_t;\theta)\,z
$$

胜局中的动作概率被提高，败局中的动作概率被降低。

### 5.4 价值网络

价值网络估计当前棋局最终获胜概率：

$$
v(s;w)\approx V^\pi(s)=\mathbb E[z\mid s]
$$

训练目标可写为均方误差：

$$
L(w)=\frac{1}{2}\left(v(s;w)-z\right)^2
$$

### 5.5 Monte Carlo Tree Search (MCTS)

**新手理解：** MCTS 是一种“边搜索边统计”的决策方法。它不会把整棵巨大的搜索树一次性展开，而是反复选择有希望的分支试探、评估、回传结果。访问次数越多、胜率越高的动作，最后越可能被选择。

MCTS 的四个步骤：

1. Selection：从根节点沿当前最有潜力的分支向下选择。
2. Expansion：扩展未访问或少访问的节点。
3. Evaluation：用 rollout 或价值网络评估叶节点。
4. Backup：把评估结果回传到路径上的节点，更新访问次数和价值估计。

常见节点评分思想是平衡 exploitation 与 exploration：

$$
\text{score}(s,a)=Q(s,a)+U(s,a)
$$

其中 $Q$ 表示当前价值估计，$U$ 表示探索项。

### 5.6 AlphaGo Zero

AlphaGo Zero 不依赖人类棋谱，而是自我博弈：

1. 当前网络指导 MCTS。
2. MCTS 产生更强的搜索策略 $\pi_{\text{MCTS}}$。
3. 自我对弈得到最终胜负 $z$。
4. 用 $(s,\pi_{\text{MCTS}},z)$ 训练新网络。

联合策略-价值网络的损失常写为：

$$
L = (z-v(s))^2 - \pi_{\text{MCTS}}^\top \log p(s) + c\|\theta\|^2
$$

其中 $p(s)$ 是网络输出的动作概率，$v(s)$ 是价值输出。

---

## 6. Sarsa

### 6.1 从折扣回报推导 TD target

**新手理解：** Sarsa 是一种 TD 控制算法，名字来自它更新时用到的五个量：State、Action、Reward、State、Action。它的特点是：下一步实际选了什么动作，就用这个动作来更新当前 Q 值，所以它学习的是“当前行为策略”的价值。

折扣回报满足递推式：

$$
U_t = R_t+\gamma U_{t+1}
$$

动作价值函数：

$$
Q^\pi(s_t,a_t)=\mathbb E[U_t\mid s_t,a_t]
$$

代入递推式：

$$
Q^\pi(s_t,a_t)
=\mathbb E[R_t+\gamma U_{t+1}\mid s_t,a_t]
$$

在策略 $\pi$ 下，$U_{t+1}$ 的期望可由下一状态下一动作的动作价值表示：

$$
Q^\pi(s_t,a_t)
=\mathbb E[R_t+\gamma Q^\pi(S_{t+1},A_{t+1})\mid s_t,a_t]
$$

用一次采样近似期望，得到 Sarsa 的 TD target：

$$
y_t = r_t+\gamma Q^\pi(s_{t+1},a_{t+1})
$$

### 6.2 表格版 Sarsa

Sarsa 使用五元组：

$$
(s_t,a_t,r_t,s_{t+1},a_{t+1})
$$

TD target：

$$
y_t=r_t+\gamma Q(s_{t+1},a_{t+1})
$$

TD error：

$$
\delta_t=Q(s_t,a_t)-y_t
$$

更新：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)-\alpha\delta_t
$$

等价写法：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha\left[y_t-Q(s_t,a_t)\right]
$$

### 6.3 神经网络版 Sarsa

用价值网络近似：

$$
q(s,a;w)\approx Q^\pi(s,a)
$$

TD target：

$$
y_t=r_t+\gamma q(s_{t+1},a_{t+1};w)
$$

TD error：

$$
\delta_t=q(s_t,a_t;w)-y_t
$$

损失：

$$
L(w)=\frac{1}{2}\delta_t^2
$$

梯度下降：

$$
w\leftarrow w-\alpha \delta_t\nabla_w q(s_t,a_t;w)
$$

---

## 7. Q-Learning

### 7.1 Sarsa 与 Q-Learning 的区别

**新手理解：** Q-Learning 和 Sarsa 很像，但更“理想化”。Sarsa 问“我下一步实际做了什么”；Q-Learning 问“如果下一步我选最好的动作，会怎样”。所以 Q-Learning 即使用带探索的行为采样，也在学习最优贪心策略。

核心口诀：

- **Sarsa：同策略（on-policy），“我怎么做，我就怎么学”。**
- **Q-Learning：异策略（off-policy），“我不一定这么做，但我朝最好的学”。**

两者的更新公式非常像，真正的差异只在 TD target 里的“下一步价值”。

Sarsa 的更新公式：

$$
Q(S_t,A_t)
\leftarrow
Q(S_t,A_t)
+\alpha\left[
R_t+\gamma Q(S_{t+1},A_{t+1})-Q(S_t,A_t)
\right]
$$

其中 target 是：

$$
y_t^{\text{Sarsa}}=r_t+\gamma Q(s_{t+1},a_{t+1})
$$

这里的 $a_{t+1}$ 是智能体按照当前行为策略**实际采样出来、下一步真的可能执行的动作**。

Q-Learning 的更新公式：

$$
Q(S_t,A_t)
\leftarrow
Q(S_t,A_t)
+\alpha\left[
R_t+\gamma\max_a Q(S_{t+1},a)-Q(S_t,A_t)
\right]
$$

其中 target 是：

$$
y_t^{\text{Q}}=r_t+\gamma \max_a Q(s_{t+1},a)
$$

这里的 $\max_a Q(s_{t+1},a)$ 表示：到了下一状态 $s_{t+1}$ 后，假设未来总能选择 Q 值最大的动作。它不关心智能体下一步实际会不会因为探索而选到别的动作。

#### 本质差异：谁来承担探索带来的风险

如果行为策略是 $\epsilon$-greedy，那么智能体大多数时候会选当前最优动作，但也会以 $\epsilon$ 的概率随机探索。

Sarsa 更新时使用实际采样到的 $A_{t+1}$：

$$
Q(S_{t+1},A_{t+1})
$$

所以它会把“探索时可能手滑、可能选错动作”的风险也算进价值估计里。

Q-Learning 更新时使用最大值：

$$
\max_a Q(S_{t+1},a)
$$

所以它默认未来会选择最优动作，不把探索失误直接算进 target。它学习的是目标贪心策略的价值，而不是当前探索行为本身的价值。

#### 悬崖行走例子

想象智能体在悬崖边走路：靠悬崖走路径更短，但探索时一旦随机走错，就可能掉下去并得到巨大惩罚。

Sarsa 的想法是：

> 我未来仍然会按当前 $\epsilon$-greedy 策略行动，既然我有概率随机探索，那靠悬崖太危险。

因此 Sarsa 会把探索导致的掉坑风险也学进去，通常学出更保守、更安全、离悬崖远一点的路线。

Q-Learning 的想法是：

> 不管我现在是不是在探索，我学习时都假设未来会选最优动作。

因此 Q-Learning 倾向于学出更短、更激进的路线。它追求理论上的最优路径，但在仍有探索噪声时，实际执行可能更容易出事故。

#### 对比表

| 对比维度 | Sarsa | Q-Learning |
|---|---|---|
| 策略类型 | 同策略（on-policy） | 异策略（off-policy） |
| 下一步价值 | $Q(S_{t+1},A_{t+1})$ | $\max_a Q(S_{t+1},a)$ |
| $A_{t+1}$ 是否来自当前行为策略 | 是，实际采样得到 | 否，直接取最大 Q 值 |
| 是否考虑探索风险 | 考虑，会把随机探索的后果算进去 | 较少考虑，默认未来按最优动作走 |
| 学习风格 | 保守、稳健、会避险 | 激进、追求最优、敢贴边 |
| 适合场景 | 真实机器人、自动驾驶、医疗决策等试错成本高的任务 | 游戏、仿真、可大量试错的离线训练任务 |
| 收敛理解 | 固定行为策略下学习该策略的价值；若逐渐减少探索，也可趋近最优 | 在合适条件下可学习最优动作价值 $Q^*$ |

#### 什么时候选 Sarsa，什么时候选 Q-Learning

如果智能体在真实世界中行动，探索错误会造成真实损失，比如机器人摔倒、自动驾驶偏航，那么 Sarsa 的保守性更有价值。它会把“我可能会随机犯错”这件事算入当前价值，因此策略更稳。

如果任务发生在虚拟环境中，比如 Atari 游戏、棋类、自建仿真环境，试错成本低，可以大量重来，那么 Q-Learning 更常用。它更直接地朝最优动作价值学习，样本利用也更方便，后续 DQN 就是典型的 Q-Learning 思路。

一句话记忆：

- **Sarsa：我下一步实际怎么走，我就按那个结果学习。**
- **Q-Learning：我下一步未必这么走，但我按照“最好能怎么走”来学习。**

### 7.2 表格版 Q-Learning

TD target：

$$
y_t=r_t+\gamma\max_a Q(s_{t+1},a)
$$

TD error：

$$
\delta_t=Q(s_t,a_t)-y_t
$$

更新：

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha\left[
r_t+\gamma\max_a Q(s_{t+1},a)-Q(s_t,a_t)
\right]
$$

### 7.3 DQN 版 Q-Learning

用 DQN 近似：

$$
Q(s,a;w)\approx Q^*(s,a)
$$

TD target：

$$
y_t=r_t+\gamma\max_a Q(s_{t+1},a;w)
$$

损失：

$$
L(w)=\frac{1}{2}\left[Q(s_t,a_t;w)-y_t\right]^2
$$

更新：

$$
w\leftarrow w-\alpha\left[Q(s_t,a_t;w)-y_t\right]\nabla_w Q(s_t,a_t;w)
$$

---

## 8. Multi-Step TD Target

### 8.1 一步 TD 与多步 TD

**新手理解：** 一步 TD 只看一步真实奖励，Monte Carlo 看完整未来回报。多步 TD 介于两者之间：先看几步真实奖励，再接上一个估计值。它是在“快更新”和“少偏差”之间折中。

一步 TD 只用一个即时奖励：

$$
y_t^{(1)}=r_t+\gamma V(s_{t+1})
$$

多步 TD 使用多个真实奖励，再在第 $n$ 步自举：

$$
y_t^{(n)}
=r_t+\gamma r_{t+1}+\gamma^2 r_{t+2}
+\cdots+\gamma^{n-1}r_{t+n-1}
+\gamma^n V(s_{t+n})
$$

### 8.2 多步回报

对动作价值函数，多步 target 可以写为：

$$
y_t^{(n)}
=r_t+\gamma r_{t+1}+\cdots+\gamma^{n-1}r_{t+n-1}
+\gamma^n Q(s_{t+n},a_{t+n})
$$

当 $n=1$ 时，就是一步 TD；当 $n$ 到达 episode 终点时，接近 Monte Carlo return。

### 8.3 一步与多步的权衡

- 一步 TD：方差小，偏差较大，更新及时。
- Monte Carlo：偏差小，方差大，需要等 episode 结束。
- 多步 TD：在偏差和方差之间折中。

---

## 9. Experience Replay

### 9.1 DQN + TD 的两个问题

**新手理解：** 神经网络训练喜欢随机、分散的数据，但智能体玩游戏得到的数据是按时间连续来的，相邻样本很像。经验回放就是把经历先存起来，再打乱抽样学习，让训练更稳定、更省样本。

幻灯片指出普通在线 TD 训练 DQN 有两个缺点：

1. Waste of Experience：每条经验只用一次，样本效率低。
2. Correlated Updates：连续 transition 高度相关，不利于神经网络优化。

### 9.2 Experience Replay

经验回放把 transition 存入 replay buffer：

$$
(s_t,a_t,r_t,s_{t+1})
$$

训练时从 buffer 中随机采样 mini-batch，再做 TD 更新。

好处：

- 同一条经验可被多次利用。
- 随机采样打破时间相关性。
- 训练更接近监督学习的 mini-batch SGD。

### 9.3 TD with Experience Replay

对采样出的 transition，仍然计算：

$$
y_j=r_j+\gamma\max_a Q(s_{j+1},a;w)
$$

$$
\delta_j=Q(s_j,a_j;w)-y_j
$$

mini-batch 损失：

$$
L(w)=\frac{1}{2m}\sum_{j=1}^m \delta_j^2
$$

### 9.4 Prioritized Experience Replay

**新手理解：** 普通经验回放是随机抽样，优先经验回放会更常抽“模型错得厉害”的样本。因为错得厉害说明模型还没学会，重复练习这些样本通常更有价值。

优先经验回放让 TD error 大的样本更容易被采到。若第 $i$ 条经验优先级为 $p_i$，采样概率可写为：

$$
P(i)=\frac{p_i^\alpha}{\sum_k p_k^\alpha}
$$

常用：

$$
p_i=|\delta_i|+\varepsilon
$$

非均匀采样会引入偏差，因此用 importance sampling 权重校正：

$$
w_i=\left(\frac{1}{N}\cdot\frac{1}{P(i)}\right)^\beta
$$

---

## 10. Target Network & Double DQN

### 10.1 Bootstrapping

**新手理解：** Bootstrapping 在强化学习中指“用自己的估计来更新自己的估计”。它能让算法不必等完整回报出现就学习，但也会带来风险：如果估计本身偏了，偏差可能被继续传播。

TD 学习中的 bootstrapping 指：用同类估计值构造更新目标。DQN 的 target：

$$
y_t=r_t+\gamma\max_a Q(s_{t+1},a;w)
$$

这里 $y_t$ 部分依赖 DQN 自己的估计。

### 10.2 高估问题

DQN 可能高估动作价值，原因有两个：

1. Maximization：对带噪声的估计取最大值会偏高。
2. Bootstrapping：偏高的估计会通过 TD target 继续传播。

若真实值为 $x_i$，无偏噪声估计为 $X_i$，虽然：

$$
\mathbb E[X_i]=x_i
$$

但通常：

$$
\mathbb E[\max_i X_i]\ge \max_i x_i
$$

于是：

$$
\max_a Q(s_{t+1},a;w)
$$

会倾向于高估真实最优动作价值。

### 10.3 Target Network

**新手理解：** Target Network 是 DQN 稳定训练的技巧。在线网络一直在变，如果 TD target 也用同一个网络算，目标会一边追一边跑。目标网络是一份“慢更新的旧网络”，专门负责算 target，让学习目标更稳定。

目标网络用参数 $w^-$ 计算 TD target：

$$
y_t=r_t+\gamma\max_a Q(s_{t+1},a;w^-)
$$

在线网络 $w$ 用梯度下降更新；目标网络 $w^-$ 隔一段时间从在线网络复制：

$$
w^- \leftarrow w
$$

或用软更新：

$$
w^-\leftarrow \tau w+(1-\tau)w^-
$$

目标网络主要缓解 bootstrapping 中“目标不断移动”的不稳定。

### 10.4 Double DQN

**新手理解：** Double DQN 解决的是 DQN 取最大值时容易高估的问题。它让在线网络负责“选哪个动作”，目标网络负责“评价这个动作值多少”。选和评拆开后，不容易因为同一套噪声把某个动作误判得过高。

普通 DQN 用同一个网络完成“选动作”和“估价值”：

$$
y_t=r_t+\gamma\max_a Q(s_{t+1},a;w^-)
$$

Double DQN 将两者拆开：

$$
a^*=\arg\max_a Q(s_{t+1},a;w)
$$

$$
y_t=r_t+\gamma Q(s_{t+1},a^*;w^-)
$$

在线网络负责选择动作，目标网络负责评估动作价值，从而缓解 maximization 带来的高估。

---

## 11. Dueling Network

### 11.1 Advantage Function

**新手理解：** Advantage 表示“这个动作比这个状态下的平均选择好多少”。有些状态本身就很好或很坏，动作之间差别不大；优势函数把“状态本身的好坏”和“动作额外带来的好坏”分开看。

优势函数表示动作比当前状态平均水平好多少：

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

最优优势函数：

$$
A^*(s,a)=Q^*(s,a)-V^*(s)
$$

其中：

$$
V^*(s)=\max_a Q^*(s,a)
$$

因此最优优势函数满足：

$$
\max_a A^*(s,a)=0
$$

且最优动作的优势为 0，非最优动作优势不大于 0。

### 11.2 Dueling Network 结构

**新手理解：** Dueling Network 是 DQN 的结构改造。它让网络分两路：一路估计状态本身价值 $V(s)$，一路估计各动作优势 $A(s,a)$，最后合成 Q 值。这样在动作差别不明显的状态中也能更高效学习。

Dueling Network 不直接让网络只输出 Q 值，而是分成两条分支：

- 状态价值分支：$V(s;w,\beta)$
- 优势函数分支：$A(s,a;w,\alpha)$

然后组合为：

$$
Q(s,a)=V(s)+A(s,a)
$$

### 11.3 不可辨识性与修正

直接相加有不唯一问题。因为对任意常数 $c$：

$$
V(s)+A(s,a) = [V(s)+c]+[A(s,a)-c]
$$

所以要加约束。常用聚合形式：

$$
Q(s,a;w,\alpha,\beta)
=V(s;w,\beta)
+A(s,a;w,\alpha)
-\frac{1}{|\mathcal A|}\sum_{a'}A(s,a';w,\alpha)
$$

这样优势函数按动作均值中心化，缓解不可辨识性。

### 11.4 Dueling Network 的直觉

在很多状态下，知道“这个状态本身好不好”比精确区分每个动作更容易。例如有些局面下所有动作都差不多，先估计 $V(s)$ 可以提高学习效率。

---

## 12. Policy Gradient with Baseline

### 12.1 原始策略梯度

**新手理解：** 原始策略梯度会用回报或 Q 值直接乘上动作概率的梯度，但回报波动很大，导致训练方向噪声大。Baseline 的出现就是为了让更新更关注“比正常水平好多少”，而不是只看绝对分数。

随机策略梯度：

$$
\nabla_\theta J(\theta)
=\mathbb E_\pi[
\nabla_\theta \log\pi(a_t\mid s_t;\theta)Q^\pi(s_t,a_t)
]
$$

### 12.2 Baseline

**新手理解：** Baseline 可以理解为“参照线”。如果一次得分 80 分，但这个状态下通常能得 75 分，那真正值得奖励的优势只有 5 分；如果通常能得 95 分，80 分反而说明动作不好。

可以从 $Q^\pi(s_t,a_t)$ 中减去与动作无关的 baseline $b(s_t)$：

$$
\nabla_\theta J(\theta)
=\mathbb E_\pi[
\nabla_\theta \log\pi(a_t\mid s_t;\theta)
(Q^\pi(s_t,a_t)-b(s_t))
]
$$

这个操作不改变梯度期望，因为：

$$
\mathbb E_{a\sim\pi}[\nabla_\theta\log\pi(a\mid s;\theta)b(s)]
=b(s)\nabla_\theta\sum_a\pi(a\mid s;\theta)=0
$$

### 12.3 Baseline 的作用

Baseline 不改变期望，但可以降低方差。常用选择：

1. $b=0$：退化为普通策略梯度。
2. $b(s)=V^\pi(s)$：得到优势函数。

若 $b(s)=V^\pi(s)$：

$$
Q^\pi(s,a)-V^\pi(s)=A^\pi(s,a)
$$

策略梯度变为：

$$
\nabla_\theta J(\theta)
=\mathbb E_\pi[
\nabla_\theta\log\pi(a_t\mid s_t;\theta)A^\pi(s_t,a_t)
]
$$

### 12.4 Monte Carlo 近似

用采样回报 $U_t$ 近似 $Q^\pi(s_t,a_t)$：

$$
g_t \approx \nabla_\theta \log\pi(a_t\mid s_t;\theta)(U_t-b(s_t))
$$

---

## 13. REINFORCE with Baseline

### 13.1 价值函数近似

**新手理解：** REINFORCE 是最基础的策略梯度算法，它等一条轨迹结束后，用实际回报来更新策略。加 baseline 后，它还训练一个价值网络预测“这个状态通常值多少”，从而减少策略更新的波动。

REINFORCE with Baseline 同时使用：

- 策略网络：$\pi(a\mid s;\theta)$
- 价值网络：$v(s;w)\approx V^\pi(s)$

### 13.2 策略梯度近似

对一条轨迹，先计算折扣回报：

$$
U_t=r_t+\gamma r_{t+1}+\gamma^2 r_{t+2}+\cdots
$$

再用价值网络作为 baseline：

$$
g_t=
\nabla_\theta\log\pi(a_t\mid s_t;\theta)
\left[U_t-v(s_t;w)\right]
$$

策略网络更新：

$$
\theta\leftarrow \theta+\beta\sum_t g_t
$$

### 13.3 价值网络更新

价值网络拟合 Monte Carlo return：

$$
L(w)=\frac{1}{2}\sum_t\left[v(s_t;w)-U_t\right]^2
$$

梯度下降：

$$
w\leftarrow w-\alpha\sum_t
\left[v(s_t;w)-U_t\right]\nabla_w v(s_t;w)
$$

### 13.4 参数共享

幻灯片提到策略网络与价值网络可共享前面几层特征提取层，然后分别输出动作概率与状态价值。这在图像输入任务中很常见。

---

## 14. Advantage Actor-Critic (A2C)

### 14.1 Actor 与 Critic

**新手理解：** A2C 是 Actor-Critic 的经典形式。它用 Critic 估计状态价值，再用一步 TD 算出 advantage。Actor 不再等整局结束，而是每一步都能根据 advantage 得到改进信号。

A2C 使用：

$$
\pi(a\mid s;\theta)
$$

作为 actor，用：

$$
v(s;w)\approx V^\pi(s)
$$

作为 critic。

### 14.2 价值函数性质

折扣回报：

$$
U_t=R_t+\gamma R_{t+1}+\gamma^2R_{t+2}+\cdots
$$

动作价值函数：

$$
Q^\pi(s_t,a_t)=\mathbb E[U_t\mid s_t,a_t]
$$

状态价值函数：

$$
V^\pi(s_t)=\mathbb E_{a_t\sim\pi}[Q^\pi(s_t,a_t)]
$$

动作价值的 Bellman 形式：

$$
Q^\pi(s_t,a_t)
=\mathbb E[R_t+\gamma V^\pi(S_{t+1})\mid s_t,a_t]
$$

状态价值的 Bellman 形式：

$$
V^\pi(s_t)
=\mathbb E_{a_t,S_{t+1}}[R_t+\gamma V^\pi(S_{t+1})\mid s_t]
$$

### 14.3 A2C 的一步 TD advantage

用一次采样近似：

$$
Q^\pi(s_t,a_t)\approx r_t+\gamma V^\pi(s_{t+1})
$$

优势函数：

$$
A^\pi(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t)
$$

用价值网络近似后：

$$
\hat A_t=r_t+\gamma v(s_{t+1};w)-v(s_t;w)
$$

这也是 TD error 的相反号写法之一。若定义：

$$
y_t=r_t+\gamma v(s_{t+1};w)
$$

则：

$$
\hat A_t=y_t-v(s_t;w)
$$

### 14.4 Actor 更新

A2C 的策略梯度：

$$
g_t=\nabla_\theta\log\pi(a_t\mid s_t;\theta)\hat A_t
$$

更新：

$$
\theta\leftarrow \theta+\beta g_t
$$

若用幻灯片中 $\delta_t=v(s_t;w)-y_t$ 的定义，则 actor 更新可写成梯度下降形式：

$$
\theta\leftarrow \theta-\beta\delta_t\nabla_\theta\log\pi(a_t\mid s_t;\theta)
$$

### 14.5 Critic 更新

TD target：

$$
y_t=r_t+\gamma v(s_{t+1};w)
$$

TD error：

$$
\delta_t=v(s_t;w)-y_t
$$

Critic 更新：

$$
w\leftarrow w-\alpha\delta_t\nabla_w v(s_t;w)
$$

---

## 15. REINFORCE versus A2C

### 15.1 A2C with Multi-Step TD Target

A2C 可以使用多步 TD target：

$$
y_t^{(n)}
=r_t+\gamma r_{t+1}+\cdots+\gamma^{n-1}r_{t+n-1}
+\gamma^n v(s_{t+n};w)
$$

优势估计：

$$
\hat A_t^{(n)}=y_t^{(n)}-v(s_t;w)
$$

### 15.2 REINFORCE with Baseline

REINFORCE with baseline 使用完整 return：

$$
U_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots
$$

优势估计：

$$
\hat A_t=U_t-v(s_t;w)
$$

### 15.3 TD Target versus Return

两者核心区别：

- A2C 使用 TD target，包含 bootstrapping。
- REINFORCE 使用完整 return，不自举。

比较：

| 方法 | Target | 是否自举 | 偏差 | 方差 |
|---|---|---|---|---|
| REINFORCE | $U_t$ | 否 | 小 | 大 |
| A2C 一步 TD | $r_t+\gamma v(s_{t+1})$ | 是 | 较大 | 小 |
| A2C 多步 TD | $y_t^{(n)}$ | 是 | 折中 | 折中 |

---

## 16. Trust Region Policy Optimization (TRPO)

### 16.1 优化基础

**新手理解：** TRPO 关注“策略每次别改太猛”。策略网络如果一步更新过大，可能从还不错的策略突然变成很差的策略。TRPO 用 KL 散度限制新旧策略差异，让每一步更新都在可信范围内。

普通策略梯度做梯度上升：

$$
\theta_{\text{new}}=\theta+\beta\nabla_\theta J(\theta)
$$

问题：如果步长太大，新策略可能突然变差。

### 16.2 Trust Region

信任域方法限制每次更新不要离旧策略太远：

$$
\max_\theta \quad \text{objective}(\theta)
$$

约束：

$$
D_{\mathrm{KL}}(\pi_{\theta_{\text{old}}}\,\|\,\pi_\theta)\le \delta
$$

其中 KL 散度衡量新旧策略差异。

### 16.3 TRPO 的替代目标

TRPO 使用重要性采样比值：

$$
r_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
$$

替代目标：

$$
L(\theta)=
\mathbb E_{S,A}\left[
r_t(\theta) Q_Π
\right]
$$

TRPO 优化问题：

$$
\max_\theta
\mathbb E_{S,A}\left[
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
 Q_Π
\right]
$$

用蒙特卡洛近似，通过连续轨迹中观测到的s,a替代策略函数，$u_t$替代$Q_Π$

subject to：

$$
\mathbb E_t\left[
D_{\mathrm{KL}}(\pi_{\theta_{\text{old}}}(\cdot\mid s_t)\,\|\,\pi_\theta(\cdot\mid s_t))
\right]\le \delta
$$

### 16.4 TRPO 与普通策略梯度

普通策略梯度只规定更新方向；TRPO 还约束更新幅度，使策略改进更稳定。

---

## 17. Discrete VS Continuous Control

### 17.1 离散动作空间

**新手理解：** 离散控制的动作是有限个按钮，比如上、下、左、右；连续控制的动作是实数，比如方向盘角度、机械臂力矩。DQN 适合有限按钮，因为能给每个按钮打分；连续动作无法逐个枚举，所以需要直接输出动作的策略网络。

离散动作空间：

$$
\mathcal A=\{a_1,a_2,\ldots,a_m\}
$$

DQN 可输出每个动作的 Q 值，并取：

$$
a^*=\arg\max_a Q(s,a;w)
$$

### 17.2 连续动作空间

连续动作空间可能是区间或向量空间：

$$
\mathcal A\subseteq \mathbb R^d
$$

例如机械臂控制中的角度、速度、力矩。

如果将连续动作离散化，维度稍高时动作数量会爆炸。例如每维离散为 $k$ 个取值，$d$ 维动作共有：

$$
k^d
$$

个离散动作。

### 17.3 连续控制的更好做法

连续控制通常直接学习策略网络：

$$
a=\mu(s;\theta)
$$

或学习随机策略：

$$
a\sim \pi(\cdot\mid s;\theta)
$$

---

## 18. Deterministic Policy Gradient (DPG)

### 18.1 确定性 Actor-Critic

**新手理解：** DPG 用于连续动作控制。它让 Actor 直接输出一个确定动作 $a=\mu(s;\theta)$，Critic 评估这个动作的 Q 值。然后通过链式法则告诉 Actor：动作往哪个方向微调，Critic 评分会上升。

DPG 使用确定策略：

$$
a=\mu(s;\theta)
$$

Critic 估计动作价值：

$$
q(s,a;w)\approx Q^\mu(s,a)
$$

### 18.2 用 TD 更新价值网络

给定 transition：

$$
(s_t,a_t,r_t,s_{t+1})
$$

下一动作由 actor 给出：

$$
a_{t+1}=\mu(s_{t+1};\theta)
$$

TD target：

$$
y_t=r_t+\gamma q(s_{t+1},a_{t+1};w)
$$

TD error：

$$
\delta_t=q(s_t,a_t;w)-y_t
$$

critic 更新：

$$
w\leftarrow w-\alpha\delta_t\nabla_w q(s_t,a_t;w)
$$

### 18.3 用 DPG 更新策略网络

Actor 的目标是让 critic 认为当前输出动作更好：

$$
\max_\theta q(s,\mu(s;\theta);w)
$$

链式法则给出确定策略梯度：

$$
\nabla_\theta J
\approx
\nabla_a q(s,a;w)\big|_{a=\mu(s;\theta)}
\nabla_\theta \mu(s;\theta)
$$

更新：

$$
\theta\leftarrow\theta+\beta\nabla_\theta J
$$

### 18.4 DPG 中的目标网络

DPG 也使用目标 actor 和目标 critic：

$$
\mu(s;\theta^-),\quad q(s,a;w^-)
$$

TD target：

$$
y_t=r_t+\gamma q(s_{t+1},\mu(s_{t+1};\theta^-);w^-)
$$

目标网络软更新：

$$
w^-\leftarrow \tau w+(1-\tau)w^-
$$

$$
\theta^-\leftarrow \tau\theta+(1-\tau)\theta^-
$$

### 18.5 随机策略与确定策略

随机策略：

$$
a\sim \pi(\cdot\mid s;\theta)
$$

确定策略：

$$
a=\mu(s;\theta)
$$

连续控制中，确定策略输出具体动作，训练时常额外加探索噪声。

---

## 19. Stochastic Policy for Continuous Control

### 19.1 连续动作中的随机策略

**新手理解：** 连续随机策略不是输出一个固定动作，而是输出一个概率分布，比如高斯分布。智能体从分布中采样动作，因此天然会探索；训练时再根据采样动作带来的回报调整分布的均值和方差。

连续动作空间下，随机策略常用高斯分布：

$$
a\sim \mathcal N(\mu(s;\theta),\Sigma(s;\theta))
$$

一维正态分布：

$$
p(a)=\frac{1}{\sqrt{2\pi}\sigma}
\exp\left(-\frac{(a-\mu)^2}{2\sigma^2}\right)
$$

多元正态分布：

$$
p(a)=
\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}
\exp\left(
-\frac{1}{2}(a-\mu)^\top\Sigma^{-1}(a-\mu)
\right)
$$

### 19.2 策略网络输出

连续随机策略网络可输出：

$$
\mu(s;\theta),\quad \Sigma(s;\theta)
$$

常见简化是只输出对角协方差：

$$
\Sigma=\mathrm{diag}(\sigma_1^2,\ldots,\sigma_d^2)
$$

为保证标准差为正，通常输出 $\log\sigma$，再取指数：

$$
\sigma=\exp(\ell)
$$

### 19.3 辅助网络与训练

幻灯片中连续随机策略训练先引入辅助网络来估计价值信号，思想与 actor-critic 一致：策略网络负责产生动作分布，价值/辅助网络负责提供训练信号。

策略梯度仍为：

$$
\nabla_\theta J(\theta)
=\mathbb E[
\nabla_\theta \log \pi(a_t\mid s_t;\theta)Q^\pi(s_t,a_t)
]
$$

用 Monte Carlo return 近似：

$$
g_t\approx
\nabla_\theta \log \pi(a_t\mid s_t;\theta)U_t
$$

也可以用 baseline 或 advantage：

$$
g_t\approx
\nabla_\theta \log \pi(a_t\mid s_t;\theta)
(U_t-v(s_t;w))
$$

### 19.4 连续随机策略的要点

- 策略输出分布，而不是单个离散动作概率。
- 动作通过采样得到，因此天然具有探索性。
- 训练仍依赖 $\log\pi(a\mid s;\theta)$ 的梯度。

---

## 20. Multi-Agent Reinforcement Learning: Basics

### 20.1 多智能体设定

**新手理解：** 多智能体强化学习研究多个智能体同时学习和决策。难点是：对一个智能体来说，其他智能体也是会变化的“环境组成部分”。所以环境不再固定，训练比单智能体更容易不稳定。

多智能体强化学习中有 $n$ 个智能体。第 $i$ 个智能体有：

- 观测或状态：$o_i$ 或 $s_i$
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

### 20.2 合作、竞争与混合关系

完全合作：

$$
r_1=r_2=\cdots=r_n
$$

所有智能体共享团队目标。

完全竞争的二人零和情形：

$$
r_1=-r_2
$$

混合合作-竞争：部分目标一致，部分目标冲突。

自利设定：每个智能体最大化自己的回报。

### 20.3 多智能体回报与价值函数

第 $i$ 个智能体的折扣回报：

$$
U_i=\sum_{t=0}^{\infty}\gamma^t r_{i,t}
$$

状态价值函数：

$$
V_i^\pi(s)=\mathbb E[U_i\mid s]
$$

动作价值函数可依赖联合动作：

$$
Q_i^\pi(s,a_1,\ldots,a_n)
$$

### 20.4 MARL 的困难：非平稳性

单智能体强化学习通常假设环境转移规律相对固定。但在多智能体中，其他智能体也在学习：

$$
\pi_j(a_j\mid o_j;\theta_j)
$$

会随训练改变。因此对智能体 $i$ 来说，环境是非平稳的。

### 20.5 单智能体策略梯度在 MARL 中的问题

若每个智能体独立使用单智能体策略梯度：

$$
\nabla_{\theta_i}J_i
=
\mathbb E[
\nabla_{\theta_i}\log\pi_i(a_i\mid o_i;\theta_i)Q_i
]
$$

由于其他智能体策略在变化，$Q_i$ 的目标分布也在变化，训练容易不稳定或不收敛。

---

## 21. Multi-Agent Reinforcement Learning: Centralized VS Decentralized

### 21.1 部分观测

**新手理解：** 多智能体里，每个智能体常常只能看到局部信息，比如一辆车只看到附近车辆，而看不到全城交通。部分观测会让决策更难，因此训练时常借助中心化信息，执行时再回到本地决策。

第 $i$ 个智能体的观测为 $o_i$，全局状态为 $s$。

部分观测：

$$
o_i \ne s
$$

完全观测：

$$
o_1=o_2=\cdots=o_n=s
$$

### 21.2 完全去中心化

每个智能体只用自己的观测和奖励训练：

$$
\pi_i(a_i\mid o_i;\theta_i)
$$

critic 也只看本地信息：

$$
q_i(o_i,a_i;w_i)
$$

优点：执行快，不需要通信。  
缺点：每个智能体看不到全局信息，其他智能体变化导致训练不稳定。

### 21.3 完全中心化

中心控制器看到所有观测、动作和奖励：

$$
\mathbf o=(o_1,\ldots,o_n),\quad
\mathbf a=(a_1,\ldots,a_n)
$$

第 $i$ 个 actor：

$$
\pi_i(a_i\mid \mathbf o;\theta_i)
$$

第 $i$ 个 critic：

$$
q_i(\mathbf o,\mathbf a;w_i)
$$

训练和执行都由中心控制器完成。

缺点：执行时所有智能体都要把观测发送给中心控制器，中心控制器再发送动作，通信与同步成本高，实时性差。

### 21.4 中心化训练 + 去中心化执行

**新手理解：** 这是多智能体里很常用的折中方案。训练时像开卷考试，critic 可以看所有智能体的信息，帮助学得更稳；执行时像闭卷考试，每个 actor 只用自己的观测独立行动，减少通信成本。

这是幻灯片重点推荐的折中架构。

训练时 critic 使用全局信息：

$$
q_i(\mathbf o,\mathbf a;w_i)
$$

执行时 actor 只依赖本地观测：

$$
a_i\sim \pi_i(\cdot\mid o_i;\theta_i)
$$

训练阶段：

1. 中心控制器收集所有智能体的观测、动作、奖励。
2. 用全局信息训练 critic。
3. 每个 actor 用对应 critic 提供的价值信号更新。

执行阶段：

1. 不再使用中心控制器和 critic。
2. 每个智能体只根据自己的观测独立决策。

### 21.5 参数共享

若智能体同质，可以共享策略参数：

$$
\pi_i(a_i\mid o_i;\theta)=\pi(a_i\mid o_i;\theta)
$$

参数共享可以：

- 减少模型参数量。
- 提高样本效率。
- 让多个智能体学习到相似行为模式。

但若智能体角色不同，强行共享参数可能限制表达能力。

---

## 22. 总结：按 PPT 顺序的核心脉络

1. 基础部分先建立概率、状态、动作、策略、奖励、转移、回报和价值函数。
2. 价值学习部分从 $Q(s,a)$ 出发，用 DQN 近似动作价值，并用 TD 学习训练。
3. 策略学习部分直接优化 $\pi(a\mid s;\theta)$，核心公式是 $\nabla\log\pi \cdot Q$。
4. Actor-Critic 把策略网络和价值网络结合，用 critic 给 actor 提供低方差训练信号。
5. AlphaGo 展示策略网络、价值网络和 MCTS 的结合。
6. TD 专题依次讲 Sarsa、Q-Learning、多步 TD。
7. DQN 高级技巧依次解决样本效率、相关样本、高估和网络结构问题。
8. 策略梯度高级部分依次引入 baseline、REINFORCE with baseline、A2C、TRPO。
9. 连续控制部分从离散/连续动作差异进入 DPG 和连续随机策略。
10. 多智能体部分重点是合作/竞争设定、非平稳性，以及中心化训练 + 去中心化执行。

## 23. 复习公式清单

策略：

$$
\pi(a\mid s)=\mathbb P(A=a\mid S=s)
$$

折扣回报：

$$
U_t=R_t+\gamma R_{t+1}+\gamma^2R_{t+2}+\cdots
$$

动作价值函数：

$$
Q^\pi(s,a)=\mathbb E_\pi[U_t\mid S_t=s,A_t=a]
$$

状态价值函数：

$$
V^\pi(s)=\mathbb E_\pi[U_t\mid S_t=s]
$$

DQN TD target：

$$
y_t=r_t+\gamma\max_a Q(s_{t+1},a;w)
$$

Sarsa target：

$$
y_t=r_t+\gamma Q(s_{t+1},a_{t+1})
$$

Q-Learning target：

$$
y_t=r_t+\gamma\max_a Q(s_{t+1},a)
$$

多步 TD target：

$$
y_t^{(n)}
=r_t+\gamma r_{t+1}+\cdots+\gamma^{n-1}r_{t+n-1}
+\gamma^n V(s_{t+n})
$$

策略梯度：

$$
\nabla_\theta J(\theta)
=\mathbb E_\pi[
\nabla_\theta\log\pi(a_t\mid s_t;\theta)Q^\pi(s_t,a_t)
]
$$

带 baseline 的策略梯度：

$$
\nabla_\theta J(\theta)
=\mathbb E_\pi[
\nabla_\theta\log\pi(a_t\mid s_t;\theta)
(Q^\pi(s_t,a_t)-b(s_t))
]
$$

优势函数：

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

A2C advantage：

$$
\hat A_t=r_t+\gamma v(s_{t+1};w)-v(s_t;w)
$$

Double DQN：

$$
a^*=\arg\max_a Q(s_{t+1},a;w)
$$

$$
y_t=r_t+\gamma Q(s_{t+1},a^*;w^-)
$$

Dueling DQN：

$$
Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal A|}\sum_{a'}A(s,a')
$$

TRPO：

$$
\max_\theta
\mathbb E_t\left[
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
\hat A_t
\right]
$$

subject to：

$$
\mathbb E_t[
D_{\mathrm{KL}}(\pi_{\theta_{\text{old}}}(\cdot\mid s_t)\,\|\,\pi_\theta(\cdot\mid s_t))
]\le \delta
$$

DPG：

$$
\nabla_\theta J
\approx
\nabla_a q(s,a;w)\big|_{a=\mu(s;\theta)}
\nabla_\theta \mu(s;\theta)
$$

连续随机策略：

$$
a\sim\mathcal N(\mu(s;\theta),\Sigma(s;\theta))
$$

多智能体联合动作：

$$
\mathbf a=(a_1,a_2,\ldots,a_n)
$$

中心化训练 critic：

$$
q_i(\mathbf o,\mathbf a;w_i)
$$

去中心化执行 actor：

$$
a_i\sim\pi_i(\cdot\mid o_i;\theta_i)
$$
