from pathlib import Path


ROOT = Path(__file__).resolve().parent


def write(folder, note, code):
    base = ROOT / folder
    (base / "学习笔记.md").write_text(note.strip() + "\n", encoding="utf-8")
    (base / "核心代码.py").write_text(code.strip() + "\n", encoding="utf-8")


write("第05讲 规划与学习", r'''
# 第 5 讲：规划与学习

## 学习目标

本讲讨论一个核心问题：如果智能体可以学习或获得环境模型，怎样利用模型在真正行动前进行“想象”和规划，从而减少真实环境交互？课程从动态规划回顾开始，依次介绍模型、规划、Dyna、优先级采样、轨迹采样、实时动态规划、rollout 和蒙特卡洛树搜索。

课件共 45 页，对应视频：[规划与学习 I](https://www.bilibili.com/video/BV196HfeKEjm)（约 34:01）和[规划与学习 II](https://www.bilibili.com/video/BV196HfeKEBr)（约 28:42）。第一段覆盖模型、规划、Dyna 和 Dyna-Q+，第二段覆盖采样方法、RTDP、rollout 和 MCTS。

## 一、从前几讲过渡到本讲

前面介绍的动态规划假设知道完整 MDP：状态转移 `P(s'|s,a)` 和奖励 `r(s,a)` 都已知。给定模型后，可以用 Bellman backup 计算价值并用贪心策略行动。Monte Carlo、TD、SARSA 和 Q-learning 则不需要完整模型，直接从真实经验更新。

两条路线各有缺点：纯规划需要准确模型，纯 model-free 学习需要大量真实试错。本讲的规划与学习把二者结合起来：从真实环境获得少量经验，学习一个模型；再用模型产生模拟经验，把已有的 backup 算法重复用于模拟数据。

## 二、模型是什么｜视频 I 约 00:00–08:00

### 1. 分布模型和样本模型

模型描述给定 `(s,a)` 后下一状态和奖励的分布：

$$p(s',r|s,a).$$

分布模型保存所有可能的 `(s',r)` 及其概率。例如掷骰子时，分布模型知道所有点数和及每种和的概率。样本模型只需要能够采样一次结果：输入 `(s,a)`，返回一个可能的 `(s',r)`。动态规划更依赖分布模型，因为它要计算期望；Dyna 或 rollout 可以只使用样本模型。

### 2. 学习模型

在确定性离散环境中，可以把每个 `(s,a)` 最近一次观察到的 `(s',r)` 存下来；在随机环境中，则统计计数：

$$\\hat P(s'|s,a)=\\frac{N(s,a,s')}{N(s,a)},\\qquad \\hat r(s,a)=\\frac{1}{N(s,a)}\\sum r.$$

样本越少，模型越不可靠。尤其是从未访问过的状态动作对，模型没有任何证据。模型学习因此也受到探索策略影响：不探索的区域既没有价值估计，也没有模型估计。

## 三、规划是什么｜视频 I 约 08:00–15:00

规划是“输入一个模型，输出一个策略”的搜索过程。状态空间规划直接在状态和动作上搜索；plan-space planning 则搜索完成任务的行动计划。本课程重点是状态空间规划。

通用规划框架是：

1. 用模型从某个状态动作对生成模拟经验；
2. 用模拟经验执行 Bellman backup；
3. 根据更新后的价值函数选择更好的动作；
4. 重复直到达到计算预算或价值收敛。

动态规划可以看成最彻底的规划：遍历状态空间、计算所有可能转移的期望。优点是模型利用充分，缺点是状态空间一大就无法全部访问。采样规划只访问一部分状态，计算少但引入采样噪声。

## 四、规划与学习的统一视角

学习使用真实环境产生的经验，规划使用模型产生的模拟经验；二者最终都可以用同一个 backup 更新 Q 或 V。比如 Q-learning 的更新

$$Q(s,a)\\leftarrow Q(s,a)+\\alpha[r+\\gamma\\max_{a'}Q(s',a')-Q(s,a)]$$

不关心 `(s',r)` 来自真实环境还是模型。区别只在于经验来源和模型误差。这个统一视角是 Dyna 的基础。

## 五、Dyna：决策、学习、模型和规划｜视频 I 约 15:00–28:00

Dyna 同时维护 Q 函数和模型。每次与真实环境交互后，经验有三种用途：

- 直接强化学习：用真实 `(s,a,r,s')` 更新 Q；
- 模型学习：把该经验写入或累计到模型；
- 规划：从已经见过的 `(s,a)` 中抽取一个，调用模型生成模拟经验，再更新 Q。

Dyna-Q 的一个循环可以写成：

1. 在真实状态 s 用 epsilon-greedy 选择 a；
2. 执行 a，得到 r 和 s'；
3. 用真实经验做一次 Q-learning 更新；
4. 更新 `Model(s,a)`；
5. 重复 k 次：随机挑一个已知 `(s,a)`，从模型得到 `(s',r)`，做模拟 Q-learning 更新；
6. 进入 s'。

k 越大，每一步真实交互后进行的内部规划越多，通常学习更快，但每步计算成本也更高。Dyna 的关键不是简单“多训练几次”，而是用模型把有限的真实经验传播到其他相关状态动作对。

### 模型偏差的风险

如果模型错误，规划会反复放大错误。例如模型错误地认为某动作总能得到 +1，Q 会在模拟经验中不断升高，即使真实环境并非如此。Dyna-Q+ 用“多久没有访问过”的时间增加探索奖励：

$$r^+=r+\\kappa\\sqrt{\\tau}.$$

长时间未访问的动作会获得更大的 bonus，帮助发现环境变化或新路径。阻碍迷宫和捷径迷宫说明：环境改变后，单纯依赖旧模型可能反应迟钝，探索 bonus 能促使智能体重新检查旧判断。

## 六、采样方法｜视频 II 约 00:00–14:00

### 1. 均匀随机采样

最简单的方法是在已知模型的状态动作对中均匀抽样。这种方法实现简单，却可能把大量计算花在价值已经稳定或根本不影响当前策略的地方。课件用 useless 和 useful 更新说明：有些 backup 几乎不会改变任何值，有些 backup 则能把奖励快速向前传播。

### 2. 优先级采样和 backward focusing

一个状态的价值发生明显变化时，它的前驱状态也可能需要更新。因此可以根据 Bellman 误差设置优先级：

$$priority(s,a)=|r+\\gamma\\max_{a'}Q(s',a')-Q(s,a)|.$$

将优先级较大的状态动作对放入队列，优先执行其 backup；更新后再检查它们的前驱。这样信息会沿着影响链反向传播，通常比均匀采样更快收敛。

优先级不能被误解成“永远只更新最大误差”。如果某些状态永远没有机会进入队列，算法可能失去覆盖；实际实现通常设置最小优先级、限制队列大小或混合随机采样。

### 3. 期望更新与采样更新

期望更新计算

$$\\mathbb E_{s',r\\sim\\hat p(\\cdot|s,a)}[r+\\gamma\\max_{a'}Q(s',a')],$$

没有单次采样噪声，但需要遍历所有可能的下一状态，分支因子大时成本很高。采样更新只取一个 `(s',r)`，计算便宜但有方差。确定性环境中样本模型足够简单；随机环境中期望更新可能浪费资源在低概率分支上。

### 4. 轨迹采样

轨迹采样从当前策略出发，让模型生成一条模拟轨迹，只更新访问到的状态。它比遍历整个状态空间更聚焦于策略真正可能到达的区域，尤其适合状态空间巨大但有效路径较少的任务。缺点是可能反复采样已经熟悉的路径，忽略低概率但重要的分支。

## 七、决策时规划｜视频 II 约 14:00–28:42

### 1. 背景规划与决策时规划

背景规划在行动间隙更新大量状态，为未来行动准备价值；Dyna 属于这一类。决策时规划只在当前状态到来时临时搜索，只关心当前该做哪个动作。棋类游戏通常不需要立即反应，适合花更多时间在当前局面展开搜索。

### 2. 实时动态规划 RTDP

RTDP 从当前状态出发，沿实时采样轨迹访问状态，并只更新这些状态的价值。它跳过策略无关区域，适合状态集合很大但单次任务只访问少量状态的情况。课件中的 Racetrack 状态包含位置和速度，完整空间很大，而实际从起点到终点只会经过其中一部分。

### 3. Rollout

Rollout 在当前状态对每个候选动作进行模拟：执行该动作后，按照一个 base policy 继续走到终止或达到深度限制，计算回报的平均值；选择估计最高的动作。它本质上是决策时的 Monte Carlo 评估。

Rollout 的质量取决于 base policy 和模拟次数。浅层 rollout 计算便宜但可能看不到长期后果；深层 rollout 更准确但动作数、轨迹长度和模拟次数会相乘增长。rollout 的改进主要来自“专注当前状态的后续”，而不是把所有状态的价值都长期保存下来。

### 4. 蒙特卡洛树搜索 MCTS

MCTS 把 rollout 组织成树，常见四步是：

1. Selection：根据树策略从根节点走到叶节点；
2. Expansion：为尚未尝试的动作添加新节点；
3. Simulation：从新节点按 rollout policy 模拟到终止；
4. Backup：把回报沿路径回传，更新访问次数和动作价值。

MCTS 不需要一次性展开整棵树，而是把计算集中在当前最有希望的分支。AlphaGo 将蒙特卡洛树搜索与策略网络、价值网络结合，说明决策时搜索和学习到的函数可以互相增强。

## 八、方法比较

| 方法 | 是否需要模型 | 更新范围 | 优点 | 主要问题 |
|---|---|---|---|---|
| 动态规划 | 完整分布模型 | 全状态空间 | 无采样偏差 | 状态空间爆炸 |
| Dyna | 学习的模型 | 随机状态动作 | 真实经验利用率高 | 模型偏差 |
| 优先级采样 | 模型 | 高误差前驱 | 信息传播快 | 需要维护队列 |
| 轨迹采样 | 样本模型 | 当前策略轨迹 | 计算集中 | 可能重复路径 |
| RTDP | 模型 | 当前实时轨迹 | 跳过无关状态 | 依赖访问覆盖 |
| Rollout | 样本模型 | 当前动作后续 | 易实现、临时搜索 | 在线计算昂贵 |
| MCTS | 样本模型 | 当前根节点树 | 搜索资源分配灵活 | 树规模和模拟质量限制 |

## 常见误区

- 有模型不代表必须做全量动态规划；样本模型和轨迹采样可能更实用。
- 规划经验不是“真实经验”，模型错误会被重复利用。
- Dyna 的 k 是每次真实交互后的规划次数，不是 episode 数量。
- 优先级采样依据的是 backup 误差或潜在影响，不只是当前奖励大小。
- rollout 只改善当前决策，不一定得到一个全局保存的最优价值表。

## 本讲自测

1. 分布模型和样本模型有什么区别？
2. Dyna 一条真实经验的三种用途是什么？
3. 为什么 Dyna-Q+ 能帮助发现环境变化后的捷径？
4. 期望更新和采样更新各自的计算与统计代价是什么？
5. MCTS 的 selection、expansion、simulation、backup 分别做什么？

## 代码对应

请结合本目录的 [核心代码.py](核心代码.py) 阅读：其中包含模型表、Dyna-Q、优先级 backup、rollout 和 MCTS 的教学骨架。
''', r'''
# 第 5 讲核心代码：规划与学习
import random
from collections import defaultdict, deque


def q_learning_backup(Q, s, a, r, next_s, gamma=0.99, alpha=0.1):
    """真实经验和模型经验都可以使用同一个 backup。"""
    target = r + gamma * max(Q[next_s].values(), default=0.0)
    Q[s][a] += alpha * (target - Q[s][a])


class TabularModel:
    """确定性教学模型：保存每个 (state, action) 的最近一次结果。"""
    def __init__(self):
        self.transitions = {}

    def update(self, state, action, reward, next_state):
        self.transitions[(state, action)] = (reward, next_state)

    def sample(self):
        key = random.choice(list(self.transitions))
        return key + self.transitions[key]


def dyna_q_step(Q, model, real_transition, planning_steps,
                gamma=0.99, alpha=0.1):
    """先用真实经验学习并更新模型，再用模型生成 planning 经验。"""
    s, a, r, next_s = real_transition
    q_learning_backup(Q, s, a, r, next_s, gamma, alpha)
    model.update(s, a, r, next_s)
    for _ in range(planning_steps):
        ps, pa, pr, pnext = model.sample()
        q_learning_backup(Q, ps, pa, pr, pnext, gamma, alpha)


def prioritized_predecessor_update(Q, model, priority_queue,
                                  gamma=0.99, alpha=0.1):
    """从最高优先级的状态动作对开始，并把变化传播给前驱。"""
    priority, state, action = priority_queue.pop()
    reward, next_state = model.transitions[(state, action)]
    old = Q[state][action]
    q_learning_backup(Q, state, action, reward, next_state, gamma, alpha)
    return old, Q[state][action]


def rollout(model, state, first_action, policy, horizon, gamma=0.99):
    """从当前状态执行候选首动作，再按 base policy 模拟。"""
    total = 0.0
    discount = 1.0
    action = first_action
    for _ in range(horizon):
        reward, next_state = model.transitions[(state, action)]
        total += discount * reward
        discount *= gamma
        state = next_state
        action = policy(state)
    return total


class MCTSNode:
    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = {}
        self.visits = 0
        self.value_sum = 0.0

    @property
    def value(self):
        return self.value_sum / max(self.visits, 1)


# MCTS 的完整实现还需要 UCB 选择、环境复制和终止判断。
# 下面的结构对应 Selection -> Expansion -> Simulation -> Backup 四步。
''')


write("第06讲 参数化的值函数和策略", r'''
# 第 6 讲：参数化的值函数和策略

## 学习目标

本讲解决表格方法无法处理的大规模 MDP：状态或动作是连续的、状态数量极大，不能为每个 `(s,a)` 保存一个独立数值。课程先介绍离散化和分桶，再引入参数化价值函数、线性特征、SGD、状态值函数近似、状态动作值函数近似、策略近似、策略梯度和 Actor-Critic。

课件共 52 页，对应视频：[参数化的值函数和策略 I](https://www.bilibili.com/video/BV1RBHfeqEHo)（约 43:36）和[参数化的值函数和策略 II](https://www.bilibili.com/video/BV1RBHfeqEWK)（约 39:07）。

## 一、为什么要函数近似｜视频 I 约 00:00–10:00

表格方法把每个状态的价值当成互相独立的记忆单元。状态空间从 `S={1,...,100}` 增加到连续二维坐标，或者 observation 变成一张图像后，表格立即不可行。更严重的是，即使两个状态非常相似，表格也不会自动共享知识。

函数近似用一个带参数的函数表示价值：

$$V^\\pi(s)\\approx V_\\theta(s),\\qquad Q^\\pi(s,a)\\approx Q_\\theta(s,a).$$

参数 theta 的数量可以远小于状态数量，因此一次更新一个样本可能同时改善相似状态。这种泛化是优势，也是风险：一个状态的错误更新可能影响许多没有被访问的状态。

## 二、离散化和分桶

连续状态可以用网格划分，例如把位置和速度分别分成若干区间，每个区间当成一个离散状态。大型离散状态也可以依据先验特征聚类或分桶。

优点是简单、直观、容易调试，且可以继续使用表格算法；缺点是边界敏感、精度有限和维度灾难。若每个维度切成 k 个桶，d 维状态大约有 `k^d` 个组合。一个二维网格可能还能接受，十几个传感器维度就会迅速失控。

## 三、特征表示

线性近似通常先将状态变成特征向量 `x(s)`，再计算

$$V_\\theta(s)=\\theta^T x(s).$$

特征可以是位置、速度、距离、是否碰撞等人工设计量，也可以由神经网络自动学习。好的特征应该保留对未来奖励有用的信息；如果特征丢失了关键状态信息，再复杂的优化也无法恢复。

以直升机控制为例，状态可能包含三维位置、三维速度和三维加速度。直接输入原始量时，量纲和尺度可能差异很大，通常需要归一化，否则某个数值范围大的特征会主导梯度。

## 四、SGD 价值函数近似｜视频 I 约 10:00–24:00

### 1. 均方误差目标

如果有目标价值 `V_target(s)`，可以最小化

$$J(\\theta)=\\frac12\\mathbb E[(V_\\theta(s)-V_{target}(s))^2].$$

单个样本的梯度更新为

$$\\theta\\leftarrow\\theta+\\alpha[V_{target}(s)-V_\\theta(s)]\\nabla_\\theta V_\\theta(s).$$

在线性函数中 `nabla_theta V_theta(s)=x(s)`，所以更新就是 prediction error 乘以特征。直觉上，预测偏低就沿特征方向提高参数，预测偏高就降低参数。

### 2. Monte Carlo 目标

MC 价值近似把完整回报 `G_t` 当监督学习标签：

$$\\theta\\leftarrow\\theta+\\alpha[G_t-V_\\theta(s_t)]\\nabla_\\theta V_\\theta(s_t).$$

它不需要模型，目标直观且在固定策略、完整 episode 下无偏，但必须等待终止，且回报方差高。

### 3. TD 目标

TD 近似用

$$Y_t=r_{t+1}+\\gamma V_\\theta(s_{t+1})$$

作为目标：

$$\\theta\\leftarrow\\theta+\\alpha[Y_t-V_\\theta(s_t)]\\nabla_\\theta V_\\theta(s_t).$$

由于目标也由当前参数产生，不能简单把它看成普通独立标签。实践中常把 bootstrap 目标视为 stop-gradient，避免梯度同时通过目标和预测端反向传播。

## 五、状态动作值函数近似｜视频 I 约 24:00–40:00

对离散动作，可以让网络输入状态并输出所有动作的 Q 值；也可以输入 `(s,a)` 输出一个标量。线性形式为

$$Q_\\theta(s,a)=\\theta^T x(s,a).$$

MC Q 近似使用 `G_t`，TD Q 近似则根据算法使用 `r+gamma Q(s',a')` 或 `r+gamma max_a'Q(s',a')`。当用函数近似时，一次更新会改变其他状态的估计，这叫 generalization；如果状态之间确实相似，它能加速学习，否则会产生 interference。

## 六、近似控制

近似 Q-learning 的结构是：

1. 用网络计算当前 `Q_theta(s,a)`；
2. 用环境转移或模型构造 target；
3. 最小化预测 Q 与 target 的差；
4. 用 epsilon-greedy 选择动作；
5. 重复收集经验和更新。

这可以看成近似策略迭代：Q 负责评估，epsilon-greedy 负责改进。由于 Q 估计不精确，策略改进也不精确，函数近似误差可能在多轮迭代中累积。

## 七、策略近似｜视频 II 约 00:00–20:00

随机策略网络输出动作概率：

$$\\pi_\\theta(a|s)=\\frac{\\exp f_\\theta(s,a)}{\\sum_{a'}\\exp f_\\theta(s,a')}.$$

其中 `f_theta` 是网络对状态动作的 score。Softmax 保证概率非负且总和为 1。其 log-probability 梯度为

$$\\nabla_\\theta\\log\\pi_\\theta(a|s)=\\nabla f_\\theta(s,a)-\\mathbb E_{a'\\sim\\pi}[\\nabla f_\\theta(s,a')].$$

因此提高一个动作概率的同时，会相对降低其他动作概率，梯度天然具有竞争关系。

连续动作可以用高斯策略，例如网络输出均值和标准差：

$$a\\sim\\mathcal N(\\mu_\\theta(s),\\sigma_\\theta(s)^2).$$

训练时要区分“采样动作”和“用于计算 log probability 的分布参数”，否则会出现无法反向传播或概率计算不一致的问题。

## 八、策略梯度

策略梯度目标是最大化长期回报，而不是最小化 Q 的预测误差：

$$\\nabla_\\theta J(\\theta)=\\mathbb E[\\nabla_\\theta\\log\\pi_\\theta(A_t|S_t)Q^\\pi(S_t,A_t)].$$

使用一个采样动作时，如果回报高，就增加该动作的 log-probability；如果回报低，就减少它。完整 episode 的 REINFORCE 用 `G_t` 替代 Q。策略梯度直接优化行为目标，但采样方差可能很高。

## 九、Actor-Critic

Actor 是策略网络，输出 `pi_theta(a|s)`；Critic 是价值网络，估计 V 或 Q。Critic 用 TD 目标训练，Actor 用 Critic 提供的 advantage 更新：

$$A(s,a)=Q(s,a)-V(s).$$

若一个动作的 Q 高于状态平均价值，advantage 为正，应提高其概率；若低于平均，advantage 为负，应降低其概率。减去 V(s) 这个 baseline 不改变策略梯度期望，却能显著降低方差。

Actor-Critic 的困难是两个网络相互依赖：Critic 不准会给 Actor 错误方向，Actor 变化又会改变 Critic 的数据分布。实际算法需要合适学习率、优势归一化、熵正则和稳定的 rollout 设计。

## 十、方法总结

| 方法 | 目标 | 优点 | 主要问题 |
|---|---|---|---|
| 表格价值 | 直接存 V/Q | 简单、可解释 | 状态空间不可扩展 |
| 线性近似 | theta 与特征线性组合 | 稳定、便于分析 | 表达能力有限、依赖特征 |
| 神经网络 Q | 状态到 Q 的映射 | 自动提取表示 | 非平稳、容易不稳定 |
| REINFORCE | log pi 乘完整回报 | 目标直接、无 critic 偏差 | 方差大、需等 episode |
| Actor-Critic | 策略梯度 + 价值估计 | 在线、方差较低 | critic 偏差会影响 actor |

## 常见误区

- 函数近似不是把表格换成神经网络这么简单；共享参数会产生泛化和干扰。
- TD target 中的 bootstrap 值通常需要 stop-gradient。
- Q(s,a) 是动作价值，V(s) 是对动作分布平均后的状态价值。
- Actor-Critic 的 critic 是辅助评价器，不等于最终部署策略。
- 连续动作中不能直接用离散动作的 argmax，要选择可微策略或数值优化方法。

## 本讲自测

1. 为什么离散化会遭遇维度灾难？
2. 写出线性 V 函数的 SGD 更新。
3. MC 价值近似和 TD 价值近似的 target 有什么不同？
4. 为什么 baseline 能降低策略梯度方差？
5. Actor 和 Critic 分别负责什么？

代码对应本目录的 [核心代码.py](核心代码.py)。
''', r'''
# 第 6 讲核心代码：参数化价值函数与策略
import numpy as np


class LinearValue:
    def __init__(self, feature_dim):
        self.theta = np.zeros(feature_dim)

    def predict(self, features):
        return float(self.theta @ features)

    def update(self, features, target, alpha=0.01):
        """prediction error * feature 是线性 SGD 梯度。"""
        error = target - self.predict(features)
        self.theta += alpha * error * features


def td_value_update(value_model, features, reward, next_features,
                    done, gamma=0.99, alpha=0.01):
    """TD target 的 bootstrap 分支在终止状态被关闭。"""
    next_value = 0.0 if done else value_model.predict(next_features)
    target = reward + gamma * next_value
    value_model.update(features, target, alpha)


def policy_gradient_loss(log_prob, advantage):
    """最大化 E[log pi * advantage] 等价于最小化其负值。"""
    return -(log_prob * advantage)


def actor_critic_target(reward, next_value, done, gamma=0.99):
    """Critic 的一步 TD target；实际框架中 next_value 通常 detach。"""
    return reward if done else reward + gamma * next_value


# PyTorch 风格伪代码：
# logits = actor(state)
# distribution = Categorical(logits=logits)
# action = distribution.sample()
# log_prob = distribution.log_prob(action)
# loss_actor = -(log_prob * advantage.detach()).mean()
# loss_critic = (value(state) - target.detach()).pow(2).mean()
# total_loss = loss_actor + value_coef * loss_critic
''')


write("第07讲 深度强化学习价值方法", r'''
# 第 7 讲：深度强化学习价值方法

## 学习目标

本讲把上一讲的参数化 Q 函数推进到深度强化学习，重点介绍 DQN、经验回放、目标网络、优先经验回放、Double DQN、Dueling DQN，并回顾 Rainbow；后半部分进入连续动作中的确定性策略梯度、DDPG 和 TD3。

课件共 52 页，对应视频：[深度强化学习价值方法 I](https://www.bilibili.com/video/BV1DtpeewESC)（约 29:27）和[深度强化学习价值方法 II](https://www.bilibili.com/video/BV1drpve3Eip)（约 36:39）。

## 一、为什么直接把 Q-learning 换成神经网络会失败｜视频 I 约 00:00–08:00

表格 Q-learning 的单步目标是

$$y=r+\\gamma\\max_{a'}Q(s',a').$$

直观想法是让网络 `Q_theta(s,a)` 拟合 y，但直接训练不稳定，主要有三个相关问题：

1. 连续轨迹中的样本高度相关，相邻帧几乎一样；
2. Q 网络的 target 依赖 Q 网络自身，目标不断移动；
3. 一个状态的动作价值被 max 选择，预测噪声会被系统性放大。

DQN 的两项关键工程改进是 replay buffer 和 target network，分别缓解样本相关性和移动目标问题。

## 二、DQN 与经验回放｜视频 I 约 08:00–18:00

### 1. 经验回放

把每一步经验 `e_t=(s_t,a_t,r_{t+1},s_{t+1},done)` 存入 replay buffer，从中随机采样 batch。这样同一条轨迹中的相邻经验不会总是连续用于梯度更新，样本之间更接近独立；旧经验也可以被多次利用，提高样本效率。

随机采样并不会让数据真正 i.i.d.，因为它们仍来自策略诱导的分布；但通常比按时间顺序训练稳定得多。buffer 太小会保留强相关近期数据，太大则可能包含过时策略产生的经验。

### 2. 目标网络

训练网络为 `Q_theta`，目标网络为较旧参数 `Q_theta_minus`：

$$y_i=r_i+\\gamma(1-d_i)\\max_{a'}Q_{\\theta^-}(s'_i,a').$$

在 C 个训练步骤后才把 theta 复制给 theta-minus。计算 loss 时，target 网络不参与梯度更新。这样 target 在一段时间内近似固定，训练网络不再追逐自己每一小步改变的目标。

### 3. DQN 算法流程

1. 用 epsilon-greedy 与环境交互；
2. 把 transition 放入 replay buffer；
3. buffer 足够大后随机取 batch；
4. 用 target network 计算 y；
5. 最小化 `(Q_theta(s,a)-y)^2`；
6. 周期性同步目标网络。

## 三、优先经验回放

均匀采样的每条经验价值相同，但 TD error 大的经验往往更值得学习。优先经验回放用

$$p_i=|y_i-Q(s_i,a_i)|+\\epsilon$$

作为优先级，以 `p_i^alpha` 归一化为采样概率。alpha=0 时退化为均匀采样，alpha 越大越强调高误差样本。

偏向高误差样本会破坏原始分布，因此通常使用重要性采样权重修正 loss：

$$w_i=\\left(NP(i)\\right)^{-\\beta}.$$

高优先级样本更常被采样，更新后必须重新计算 priority，否则队列会使用过期误差。

## 四、Double DQN：减少过高估计｜视频 I 约 18:00–25:00

max 操作会偏向选择偶然估计偏高的动作。即使每个动作估计误差均值为 0，`max` 的期望也通常大于真实最大值，动作数量越多越严重。

DQN 用同一个网络同时决定动作和评估动作：

$$y=r+\\gamma Q_{\\theta^-}(s',\\arg\\max_a Q_{\\theta^-}(s',a)).$$

Double DQN 分离两步：

$$a^*=\\arg\\max_a Q_\\theta(s',a),\\qquad y=r+\\gamma Q_{\\theta^-}(s',a^*).$$

训练网络负责选择，旧目标网络负责评价。两个网络误差不完全同步，就能降低 max 选择带来的过估计。

## 五、Dueling DQN｜视频 I 约 25:00–29:27

Dueling 架构把 Q 分成状态价值 V(s) 和动作优势 A(s,a)：

$$Q(s,a)=V(s)+A(s,a).$$

如果某个状态下所有动作差别很小，直接学习每个动作 Q 会重复估计相似信息；Dueling 网络可以先判断“这个状态总体好不好”，再判断动作相对优势。为避免 V 和 A 不可辨识，常用聚合：

$$Q(s,a)=V(s)+A(s,a)-\\frac1{|A|}\\sum_{a'}A(s,a').$$

它在动作影响较小的状态尤其有帮助，例如“原地不动”是多数动作时，状态价值分支可以更有效学习。

## 六、Rainbow 的组合思想

Rainbow 不是一个单独的新 backup，而是组合多种 value-based 改进：Double DQN、Dueling 网络、优先经验回放、多步学习、分布式 Q 和 noisy network 等。组合时要注意组件之间的交互，不能认为每项改进在任何环境中都独立带来收益。

## 七、确定性策略梯度｜视频 II 约 00:00–12:00

离散动作策略可以枚举所有动作，但连续动作无法简单做 `argmax`。确定性策略写作

$$a=\\mu_\\theta(s).$$

如果有可微的 Q 函数，链式法则给出

$$\\nabla_\\theta J(\\theta)=\\mathbb E_{s\\sim\\rho^\\mu}[\\nabla_\\theta\\mu_\\theta(s)\\nabla_a Q_w(s,a)|_{a=\\mu_\\theta(s)}].$$

Actor 产生动作，Critic 评价动作；梯度先沿 Q 对动作的导数，再沿 Actor 对参数的导数传回。

确定性策略本身没有随机性，探索必须额外加入动作噪声，例如 Gaussian 或 Ornstein–Uhlenbeck 噪声。训练和评估时要区分带噪声行为动作与无噪声策略动作。

## 八、DDPG｜视频 II 约 12:00–25:00

DDPG 把 DQN 的稳定化技巧与确定性 Actor-Critic 结合：

- replay buffer：采样 off-policy batch；
- target actor：产生下一动作；
- target critic：评价下一动作；
- soft update：`theta_target <- tau theta + (1-tau) theta_target`；
- 行为动作加噪声进行探索。

Critic target 为

$$y=r+\\gamma Q_{w^-}(s',\\mu_{\\theta^-}(s')).$$

Actor 最大化 `Q_w(s,mu_theta(s))`，通常实现为最小化其负值。DDPG 对超参数、奖励尺度和网络初始化敏感，容易因为 critic 错误而产生不稳定 Actor 更新。

## 九、TD3：双 Critic、延迟策略更新、目标平滑｜视频 II 约 25:00–36:39

TD3 针对 DDPG 的过估计和策略利用 critic 漏洞问题，包含三项关键改进：

1. Twin critics：训练两个 Q，target 使用较小值；
2. Target policy smoothing：给 target actor 动作加截断噪声，避免 critic 在某个尖锐错误点被利用；
3. Delayed policy update：critic 更新多次后再更新一次 Actor，让评价器先更可靠。

目标写作

$$y=r+\\gamma\\min_{i=1,2}Q_{w_i^-}(s',\\mu_{\\theta^-}(s')+\\epsilon).$$

TD3 的直觉是：宁可保守地低估，也不要让 Actor 追逐一个偶然过高的 Q 峰值。它并不保证所有连续控制任务都稳定，但通常比原始 DDPG 更鲁棒。

## 十、算法演进主线

`Q-learning -> DQN`：用网络近似 Q；

`DQN -> Double/Dueling/PER`：减少过估计、提高表示效率、把计算集中在有学习价值的样本；

`DQN -> DPG/DDPG`：从离散动作扩展到连续动作；

`DDPG -> TD3`：控制 critic 过估计和 Actor 更新过快的问题。

## 常见误区

- target network 不只是“另一个网络”，它必须在 target 计算中停止梯度并延迟同步。
- Double DQN 不是简单使用两个网络取平均，而是分离 action selection 和 action evaluation。
- Dueling 的 V 和 A 分支需要可辨识的聚合方式。
- DDPG 的行为策略可以带噪声，但 target policy 通常不能把探索噪声原样带入。
- TD3 的两个 critic 不应共享完全相同的输出，否则 twin 的独立性会减弱。

## 本讲自测

1. replay buffer 和 target network 分别解决什么问题？
2. 为什么 max 会产生 Q 过高估计？
3. Double DQN 的选择网络和评价网络分别是谁？
4. Dueling 网络中的 V 和 A 各自表达什么？
5. TD3 的三项改进各解决什么问题？

代码对应本目录的 [核心代码.py](核心代码.py)。
''', r'''
# 第 7 讲核心代码：DQN、DDPG、TD3
import random
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity):
        self.data = deque(maxlen=capacity)

    def add(self, transition):
        self.data.append(transition)

    def sample(self, batch_size):
        return random.sample(self.data, batch_size)


def dqn_target(reward, next_q_target, done, gamma=0.99):
    """next_q_target 来自冻结的 target network。"""
    return reward if done else reward + gamma * max(next_q_target)


def double_dqn_target(reward, next_q_online, next_q_target,
                      done, gamma=0.99):
    """online 选动作，target network 评价该动作。"""
    if done:
        return reward
    action = max(range(len(next_q_online)), key=next_q_online.__getitem__)
    return reward + gamma * next_q_target[action]


def dueling_combine(value, advantage):
    """减去平均 advantage，避免 V/A 分解不唯一。"""
    mean_advantage = sum(advantage) / len(advantage)
    return [value + a - mean_advantage for a in advantage]


def soft_update(target_params, online_params, tau=0.005):
    for key in target_params:
        target_params[key] = ((1 - tau) * target_params[key]
                              + tau * online_params[key])


def td3_target(reward, next_action, critic1_target, critic2_target,
               next_state, done, gamma=0.99):
    """实际代码还会对 next_action 加截断 target policy smoothing noise。"""
    if done:
        return reward
    q1 = critic1_target(next_state, next_action)
    q2 = critic2_target(next_state, next_action)
    return reward + gamma * min(q1, q2)


# PyTorch 风格训练顺序：
# 1. 从 replay buffer 采样 batch；
# 2. 用 target critic/actor 计算 detached target；
# 3. 更新两个 critic；
# 4. 每 delayed_policy_steps 步更新 actor；
# 5. soft update actor target 和 critic target。
''')


write("第08讲 深度强化学习策略方法", r'''
# 第 8 讲：深度强化学习策略方法

## 学习目标

本讲重点是直接优化策略的深度强化学习方法：神经网络策略梯度、Actor-Critic、A3C、TRPO 和 PPO。核心问题是：策略梯度目标虽然贴合强化学习目标，但采样噪声大、步长难调、策略更新会改变数据分布；后续算法逐步加入 Critic、并行采样和 trust region 约束。

课件共 44 页，对应视频：[深度强化学习策略方法 I](https://www.bilibili.com/video/BV199pzeUEMA)（约 36:22）和[深度强化学习策略方法 II](https://www.bilibili.com/video/BV199pzeUEgQ)（约 14:50）。

## 一、神经网络策略梯度｜视频 I 约 00:00–12:00

### 1. Softmax 策略

离散动作策略网络输出 logits `f_theta(s,a)`，经过 softmax 得到

$$\\pi_\\theta(a|s)=\\frac{e^{f_\\theta(s,a)}}{\\sum_{a'}e^{f_\\theta(s,a')}}.$$

使用 log trick 后，策略梯度样本为

$$\\nabla_\\theta\\log\\pi_\\theta(a|s)Q(s,a).$$

它的更新方向具有清晰解释：优势动作的概率上升，劣势动作的概率下降。实际实现使用 `Categorical(logits=logits)` 计算采样动作和 log probability，避免手动 softmax 造成数值问题。

### 2. 与 Q-learning 的区别

Q-learning 最小化 TD error，目标是学习一个价值函数；策略梯度直接最大化策略产生的长期回报。Q-learning 适合离散动作并能隐式得到策略；策略梯度天然支持随机策略和连续动作，但需要从轨迹估计梯度。

策略梯度不等于“不需要价值函数”。REINFORCE 使用 return 作为高方差估计，Actor-Critic 用 Critic 估计价值，以更低方差提供 advantage。

## 二、Actor-Critic 与 A2C｜视频 I 约 12:00–20:00

### 1. Baseline 和 advantage

对状态 s，动作 Q 值可能整体偏高或偏低。真正有用的是动作相对该状态平均水平的优势：

$$A^\\pi(s,a)=Q^\\pi(s,a)-V^\\pi(s).$$

使用 baseline `V(s)` 不改变策略梯度的期望，因为在动作分布下 baseline 项的期望梯度为 0；但它能减少回报的共同偏移，让梯度更稳定。

一步 advantage 可以用 TD error 估计：

$$\\hat A_t=r_{t+1}+\\gamma V(s_{t+1})-V(s_t).$$

多步 return 或 GAE 则在低方差和低偏差之间提供更灵活的平衡。

### 2. A3C

A3C 是 Asynchronous Advantage Actor-Critic。它启动多个 worker，每个 worker 在独立环境中采样一小段轨迹，然后把局部梯度异步应用到共享全局网络。多个 worker 的不同状态和不同探索轨迹可以降低样本相关性，并充分利用多核 CPU。

典型流程：

1. worker 从全局网络复制局部参数；
2. 在环境中运行 t_max 步或直到终止；
3. 从片段末尾反向计算 n-step return；
4. 计算 Actor loss、Critic loss 和熵正则；
5. 把局部梯度同步到全局网络；
6. 清空局部轨迹，继续采样。

异步更新带来速度，也带来 stale gradient：worker 计算梯度时使用的参数可能已经被其他 worker 更新。A2C 是同步版本，等待所有 worker 的 batch 后统一更新，工程上更容易复现和调试。

## 三、为什么普通策略梯度步长难调｜视频 I 约 20:00–36:22

策略梯度通常用旧策略采样数据，然后更新策略。如果步长太小，学习慢；如果步长太大，新策略可能跳到一个性能更差的区域。更麻烦的是，策略更新后，下一轮数据分布也变了，旧数据对新策略的估计不再可靠。

问题可以概括为：

- 梯度估计有噪声；
- 不同状态、不同动作的梯度尺度差异大；
- 一次更新改变动作概率和状态访问分布；
- 性能目标是期望，不能只看单个 batch 的 loss。

TRPO 和 PPO 都通过限制策略变化来解决这个问题。

## 四、TRPO｜视频 II 约 00:00–07:00

### 1. 代理目标

用旧策略 `pi_old` 采样状态，再评估新策略 `pi_theta` 选择动作的优势，可以构造代理目标

$$L_{\\pi_{old}}(\\pi_\\theta)=\\mathbb E_{s\\sim\\rho_{old},a\\sim\\pi_\\theta}[A^{\\pi_{old}}(s,a)].$$

用重要性采样改写为旧数据可计算的形式：

$$L(\\theta)=\\mathbb E_{s,a\\sim\\pi_{old}}\\left[\\frac{\\pi_\\theta(a|s)}{\\pi_{old}(a|s)}A_{old}(s,a)\\right].$$

概率比率 `r_theta` 衡量新策略相对旧策略提高或降低了某动作的概率。

### 2. KL trust region

TRPO 最大化代理目标，同时约束平均 KL 散度：

$$\\max_\\theta L(\\theta)\\quad\\text{s.t.}\\quad \\mathbb E_s[KL(\\pi_{old}(\\cdot|s)||\\pi_\\theta(\\cdot|s))]\\leq\\delta.$$

KL 限制策略分布不要变化过大。理论上，性能差异可以被代理目标和分布偏移误差控制；只要信赖域足够小，代理目标的提升能带来真实目标的近似单调提升。

### 3. 共轭梯度与线性搜索

TRPO 的约束优化不能简单用普通 SGD。常见近似是在当前点对目标做一阶展开、对 KL 做二阶展开，得到带 Fisher 信息矩阵的自然梯度方向；再使用共轭梯度近似求解方向，并通过 backtracking line search 检查实际 KL 和 surrogate improvement。

这也是 TRPO 实现复杂的原因：需要计算 Hessian-vector product、处理约束、进行线性搜索，代码和调参成本高。

## 五、PPO｜视频 II 约 07:00–14:50

### 1. Clipped surrogate objective

PPO 使用旧策略采集数据，定义

$$r_t(\\theta)=\\frac{\\pi_\\theta(a_t|s_t)}{\\pi_{old}(a_t|s_t)}.$$

如果 advantage 为正，希望提高概率；如果 advantage 为负，希望降低概率。但概率比率不能无限变化，于是使用

$$L^{CLIP}=\\mathbb E[\\min(r_tA_t,\\operatorname{clip}(r_t,1-\\epsilon,1+\\epsilon)A_t)].$$

当更新朝有利方向走得过远时，clip 项阻止继续获得目标收益；当更新方向不利时，min 选择更保守的结果。它不是把概率直接截断，而是把 surrogate objective 截断。

### 2. PPO 的其他目标

PPO 常用三部分 loss：

- policy loss：clipped surrogate；
- value loss：Critic 拟合 return；
- entropy bonus：鼓励策略保持一定随机性，避免过早坍缩。

也可以使用自适应 KL penalty：如果新旧策略 KL 太大，增大 beta；KL 太小则减小 beta。实际代码中常监控 approximate KL、clip fraction、entropy、value loss 和 episodic return。

### 3. PPO 训练循环

1. 用当前策略并行采样固定长度 rollout；
2. 用 Critic 估计 value 和 bootstrap value；
3. 计算 return 和 advantage，常进行 advantage normalization；
4. 固定这批数据，多轮 minibatch SGD 更新 Actor/Critic；
5. 丢弃旧数据，用新策略重新采样。

PPO 是 on-policy 方法，旧数据不能像 DQN replay buffer 那样长期反复使用，否则概率比率和分布假设会失效。它可以在一个 rollout 上做若干 epoch，但不能无限重复。

## 六、A3C、TRPO、PPO 对比

| 方法 | 策略更新 | 数据使用 | 稳定性手段 | 主要代价 |
|---|---|---|---|---|
| A3C | 异步 Actor-Critic | 在线局部轨迹 | 多 worker、advantage | 异步难复现 |
| A2C | 同步 Actor-Critic | 在线 batch | advantage、同步更新 | 需要等待 worker |
| TRPO | 约束优化 | 近似 on-policy | KL trust region | 实现复杂 |
| PPO | 一阶 SGD | 短期重复使用 rollout | ratio clipping/KL | 仍是 on-policy |

## 七、实践中的稳定性清单

- 对 advantage 做均值方差归一化；
- 对奖励或 observation 做合理尺度处理；
- 终止状态不要错误 bootstrap；
- Actor 更新时把 advantage detach，避免反向影响 Critic；
- 监控 entropy，熵过快下降常意味着策略过早确定；
- 监控 clip fraction 和 KL，判断 PPO 是否更新过大；
- 使用多个随机种子，不要用单次曲线判断算法优劣。

## 常见误区

- PPO 的 clip 不是裁剪 action，也不是裁剪梯度，而是裁剪策略概率比率在目标函数中的贡献。
- PPO 不是完全 off-policy；它只允许在旧策略附近有限重复使用 rollout。
- advantage 为负时，clip 的方向和直觉容易弄反，应严格使用 min 目标。
- TRPO 的单调提升是建立在近似和约束条件上的理论保证，不等于每个深度实现都严格单调。
- A3C 的异步不只是并行跑环境，还包含共享参数和异步梯度更新。

## 本讲自测

1. 为什么策略梯度步长过大会导致数据分布变坏？
2. baseline 为什么不改变期望梯度？
3. TRPO 的 KL 约束限制了什么？
4. PPO 的 `min` 和 `clip` 如何避免过大的策略更新？
5. 为什么 PPO rollout 不能像 DQN 经验一样长期重复使用？

代码对应本目录的 [核心代码.py](核心代码.py)。
''', r'''
# 第 8 讲核心代码：策略梯度、A3C、TRPO、PPO
import numpy as np


def reinforce_loss(log_probs, returns):
    """REINFORCE：高回报轨迹提高其动作 log-probability。"""
    return -np.mean([log_p * G for log_p, G in zip(log_probs, returns)])


def generalized_advantage(rewards, values, next_values,
                          dones, gamma=0.99, lam=0.95):
    """GAE 教学实现；实际代码通常对向量 batch 做反向扫描。"""
    advantages = np.zeros(len(rewards))
    gae = 0.0
    for t in reversed(range(len(rewards))):
        bootstrap = 0.0 if dones[t] else next_values[t]
        delta = rewards[t] + gamma * bootstrap - values[t]
        gae = delta + gamma * lam * (0.0 if dones[t] else gae)
        advantages[t] = gae
    return advantages


def ppo_clipped_objective(old_log_prob, new_log_prob, advantage,
                          clip_eps=0.2):
    """返回单个样本的保守 surrogate objective。"""
    ratio = np.exp(new_log_prob - old_log_prob)
    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    return min(ratio * advantage, clipped * advantage)


def ppo_losses(old_log_probs, new_log_probs, advantages,
               returns, values, clip_eps=0.2, value_coef=0.5,
               entropy=0.0, entropy_coef=0.01):
    policy_terms = [
        ppo_clipped_objective(o, n, a, clip_eps)
        for o, n, a in zip(old_log_probs, new_log_probs, advantages)
    ]
    policy_loss = -np.mean(policy_terms)
    value_loss = np.mean((np.asarray(values) - np.asarray(returns)) ** 2)
    total = policy_loss + value_coef * value_loss - entropy_coef * entropy
    return total, policy_loss, value_loss


# TRPO 教学伪代码：
# 1. 用旧策略采样；
# 2. 计算 surrogate gradient；
# 3. 用 Fisher-vector product 和共轭梯度求自然梯度方向；
# 4. backtracking line search，直到 KL 约束满足且 surrogate 提升。


# A3C/A2C 的训练结构：多个 worker 产生 rollout，计算 n-step return 和
# advantage，然后把 Actor/Critic 梯度应用到共享网络；A2C 等待所有 worker 后同步。
''')


print("Generated detailed notes and code for lectures 05-08")
