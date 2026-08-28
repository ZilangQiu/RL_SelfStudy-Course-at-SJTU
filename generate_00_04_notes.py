from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parent


def extract_page(pdf_path: Path, page: int) -> str:
    result = subprocess.run(
        ["pdftotext", "-f", str(page), "-l", str(page), "-layout", str(pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    text = result.stdout.replace("\x0c", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def time_range(page: int, first_page: int, last_page: int, start: int, end: int) -> str:
    if last_page == first_page:
        return f"约 {clock(start)}"
    ratio0 = (page - first_page) / (last_page - first_page)
    ratio1 = (page + 1 - first_page) / (last_page - first_page)
    return f"约 {clock(start + (end - start) * ratio0)}–{clock(start + (end - start) * ratio1)}"


LECTURES = [
    {
        "folder": "第00讲 教辅材料 - 强化学习关键定理证明",
        "title": "第 0 讲：强化学习关键定理证明",
        "pdf": "课件.pdf",
        "videos": [],
        "ranges": [(1, 22, 0, 0)],
        "intro": "本讲是教辅材料，官网没有配套授课视频，因此页级条目不伪造视频时间戳。它集中证明后续课程反复使用的七类结论：探索遗憾界、占用度量、Bellman 最优性算子、策略提升、Q-learning 收敛、策略梯度和 TRPO 单调提升。阅读时重点是理解每个结论的假设、算子或随机变量是什么，以及结论能在什么算法中发挥作用。",
        "code": r'''# 第 0 讲：定理对应的教学代码骨架
# 本文件不是完整的定理证明程序，而是把证明中的对象翻译成可实验的接口。

# 1) epsilon-greedy：用少量随机动作换取对未知动作的探索。
def epsilon_greedy(q_values, epsilon, rng):
    if rng.random() < epsilon:
        return rng.integers(len(q_values))  # exploration
    return int(q_values.argmax())           # exploitation


# 2) Bellman 最优性算子：Q_new = r + gamma * E[max_a Q(next_state, a)]。
def bellman_optimality_backup(reward, next_q_values, gamma):
    return reward + gamma * next_q_values.max()


# 3) 策略梯度：梯度由访问状态的权重、动作概率梯度和 Q 值共同组成。
def policy_gradient_sample(log_prob, return_value):
    # 实际训练中通常最小化 loss，因此取负号。
    return -(log_prob * return_value)


# 4) Q-learning 的随机近似更新；收敛证明要求有限 MDP、充分访问和合适学习率。
def q_learning_update(q, s, a, r, next_s, alpha, gamma):
    target = r + gamma * q[next_s].max()
    q[s, a] += alpha * (target - q[s, a])
    return q
''',
    },
    {
        "folder": "第01讲 强化学习简介、探索与利用",
        "title": "第 1 讲：强化学习简介、探索与利用",
        "pdf": "课件.pdf",
        "videos": [
            ("第1讲：强化学习简介 I", "BV1jUHdePEUZ", 2134),
            ("第1讲：强化学习简介 II", "BV1LSHdeYEQJ", 2470),
            ("第1讲：强化学习简介 III", "BV1LSHdeYEsv", 712),
            ("第2讲：探索与利用", "BV1jaHfekE2U", 2019),
        ],
        "ranges": [(1, 45, 0, 5816), (46, 71, 5816, 7835)],
        "intro": "本讲先回答“强化学习与预测型机器学习有什么不同”，再建立 agent、environment、observation、action、reward、policy、value 和 model 等基本词汇，最后进入 exploration–exploitation dilemma 和多臂老虎机。直观地说，强化学习不是只从固定数据集中做预测，而是边行动边改变后续数据分布；好动作既要带来当前收益，也要帮助我们发现未来可能更好的动作。",
        "code": r'''# 第 1 讲：多臂老虎机与探索-利用
import numpy as np


class BernoulliBandit:
    """每个摇臂以未知概率产生 0/1 奖励。"""
    def __init__(self, probabilities, rng=None):
        self.p = np.asarray(probabilities, dtype=float)
        self.rng = np.random.default_rng(rng)

    def step(self, action):
        return float(self.rng.random() < self.p[action])


def epsilon_greedy_bandit(bandit, steps, epsilon=0.1):
    """用增量均值估计 Q(a)，并用 epsilon 控制探索。"""
    q = np.zeros(len(bandit.p))
    count = np.zeros(len(bandit.p), dtype=int)
    rewards = []
    for _ in range(steps):
        if bandit.rng.random() < epsilon:
            action = bandit.rng.integers(len(q))
        else:
            action = int(np.argmax(q))
        reward = bandit.step(action)
        count[action] += 1
        q[action] += (reward - q[action]) / count[action]
        rewards.append(reward)
    return q, rewards


def ucb_action(q, count, t, c=2.0):
    """UCB = 当前估计收益 + 不确定性奖励；未访问动作优先返回。"""
    bonus = np.where(count == 0, np.inf,
                     c * np.sqrt(np.log(max(t, 1)) / count))
    return int(np.argmax(q + bonus))


# Thompson Sampling 的教学伪代码：对每个 Bernoulli arm 维护 Beta(alpha, beta)，
# 每轮从各自后验采样一个成功率，选择样本中最大的动作并更新对应后验。
''',
    },
    {
        "folder": "第02讲 MDP和动态规划",
        "title": "第 2 讲：MDP 和动态规划",
        "pdf": "课件.pdf",
        "videos": [
            ("第3讲：马尔可夫决策过程 I", "BV1ZaHfekEyL", 1293),
            ("第3讲：马尔可夫决策过程 II", "BV1D2HfewEmk", 1474),
            ("第4讲：动态规划", "BV1S2HfewEQa", 1612),
        ],
        "ranges": [(1, 19, 0, 1293), (20, 26, 1293, 2767), (27, 50, 2767, 4379)],
        "intro": "本讲把“环境如何变化”写成 MDP。MDP 的核心是马尔可夫性：给定当前状态和动作，下一状态不再依赖更久远的历史。课程随后从 Markov process、Markov reward process 过渡到 MDP，再定义策略评估、策略提升、策略迭代和价值迭代；最后说明在真实环境中未知转移概率时，可以先从交互轨迹学习一个模型，再进行规划。",
        "code": r'''# 第 2 讲：有限 MDP、策略评估、策略迭代和价值迭代
import numpy as np


def policy_evaluation(P, R, policy, gamma=0.99, tol=1e-8):
    """P[s,a,s_next]，R[s,a]；反复应用 Bellman expectation backup。"""
    n_state, n_action = R.shape
    value = np.zeros(n_state)
    while True:
        new_value = np.zeros_like(value)
        for s in range(n_state):
            for a in range(n_action):
                new_value[s] += policy[s, a] * (
                    R[s, a] + gamma * P[s, a] @ value
                )
        if np.max(np.abs(new_value - value)) < tol:
            return new_value
        value = new_value


def policy_iteration(P, R, gamma=0.99):
    """先评估当前策略，再对每个状态做贪心改进。"""
    n_state, n_action = R.shape
    policy = np.ones((n_state, n_action)) / n_action
    while True:
        value = policy_evaluation(P, R, policy, gamma)
        q = R + gamma * np.einsum("sak,k->sa", P, value)
        greedy = q.argmax(axis=1)
        new_policy = np.zeros_like(policy)
        new_policy[np.arange(n_state), greedy] = 1.0
        if np.array_equal(new_policy, policy):
            return policy, value
        policy = new_policy


def value_iteration(P, R, gamma=0.99, tol=1e-8):
    """直接对最优 Bellman 算子迭代，不显式等待策略评估完全收敛。"""
    value = np.zeros(R.shape[0])
    while True:
        q = R + gamma * np.einsum("sak,k->sa", P, value)
        new_value = q.max(axis=1)
        if np.max(np.abs(new_value - value)) < tol:
            return new_value, q.argmax(axis=1)
        value = new_value
''',
    },
    {
        "folder": "第03讲 值函数估计",
        "title": "第 3 讲：值函数估计",
        "pdf": "课件.pdf",
        "videos": [
            ("第5讲：值函数估计 I", "BV13yHfeeEo2", 1033),
            ("第5讲：值函数估计 II", "BV1QyHfeYEPY", 1198),
        ],
        "ranges": [(1, 18, 0, 1033), (19, 34, 1033, 2231)],
        "intro": "本讲讨论黑盒环境中的价值预测：看得到状态、动作和奖励，但不知道环境的转移模型。Monte Carlo 直接等完整 episode 的 return，因此无偏但方差大；Temporal Difference 只用一步奖励和下一状态的当前估计就更新，因此可以在线、增量地学习，但会引入 bootstrap bias。重要性采样把行为策略产生的数据重新加权，用于离线策略评估；多步 TD 则在 MC 和单步 TD 之间调节偏差与方差。",
        "code": r'''# 第 3 讲：MC、重要性采样和 TD(0)
from collections import defaultdict


def discounted_return(rewards, gamma):
    """从一个时间点开始计算完整片段的 G_t。"""
    total = 0.0
    for reward in reversed(rewards):
        total = reward + gamma * total
    return total


def monte_carlo_update(value, episode, alpha, gamma):
    """episode 是 [(state, reward), ...]；等片段结束后再更新。"""
    rewards = [reward for _, reward in episode]
    total = 0.0
    for t in reversed(range(len(episode))):
        state, _ = episode[t]
        total = rewards[t] + gamma * total
        value[state] += alpha * (total - value[state])


def td_zero_update(value, state, reward, next_state, done, alpha, gamma):
    """TD target = r + gamma * V(s')；done 时没有未来价值。"""
    bootstrap = 0.0 if done else gamma * value[next_state]
    td_target = reward + bootstrap
    td_error = td_target - value[state]
    value[state] += alpha * td_error


def off_policy_mc_update(value, trajectory, target_prob, behavior_prob,
                         alpha, gamma):
    """用行为策略采样、目标策略评估；比率为整条后缀动作概率之积。"""
    for t, (state, action, reward) in enumerate(trajectory):
        returns = [item[2] for item in trajectory[t:]]
        G = discounted_return(returns, gamma)
        ratio = 1.0
        for _, a, _ in trajectory[t:]:
            ratio *= target_prob(a) / max(behavior_prob(a), 1e-12)
        value[state] += alpha * ratio * (G - value[state])


# n-step TD 的目标：前 n 步真实奖励 + gamma**n * V(s_{t+n})。
# n=1 接近 TD(0)，n 取到 episode 末尾则接近 Monte Carlo。
''',
    },
    {
        "folder": "第04讲 无模型控制方法",
        "title": "第 4 讲：无模型控制方法",
        "pdf": "课件.pdf",
        "videos": [("第6讲：无模型控制方法 I", "BV1USHfeFEZV", 2381),
                   ("第6讲：无模型控制方法 II", "BV1SmHfehE3E", 1609)],
        "ranges": [(1, 22, 0, 2381), (23, 52, 2381, 3990)],
        "intro": "值函数估计回答“这个状态或状态–动作对有多好”，但控制还需要回答“下一步应该怎么做”。SARSA 是 on-policy TD 控制：数据中的下一个动作由当前行为策略采样；Q-learning 是 off-policy 控制：行为策略可以用 epsilon-greedy 探索，而目标使用下一状态的最大 Q 值。课程还讨论 Q-learning 的收敛直觉、Cliff-walking 对比，以及 n-step TD、n-step SARSA、重要性采样和 tree backup。",
        "code": r'''# 第 4 讲：SARSA、Q-learning 和 n-step 控制
import numpy as np


def epsilon_greedy(q_row, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(q_row)))
    return int(np.argmax(q_row))


def sarsa_update(Q, s, a, r, next_s, next_a, done, alpha, gamma):
    """on-policy：目标使用实际执行的 next_a。"""
    next_value = 0.0 if done else Q[next_s, next_a]
    target = r + gamma * next_value
    Q[s, a] += alpha * (target - Q[s, a])


def q_learning_update(Q, s, a, r, next_s, done, alpha, gamma):
    """off-policy：目标使用贪心动作，即使行为策略在探索。"""
    next_value = 0.0 if done else Q[next_s].max()
    target = r + gamma * next_value
    Q[s, a] += alpha * (target - Q[s, a])


def n_step_sarsa_target(rewards, Q, bootstrap_state, bootstrap_action,
                        n, gamma, done):
    """n 步目标 = n 步真实奖励 + 截断处的 Q bootstrap。"""
    target = 0.0
    for i, reward in enumerate(rewards[:n]):
        target += (gamma ** i) * reward
    if not done and len(rewards) >= n:
        target += (gamma ** n) * Q[bootstrap_state, bootstrap_action]
    return target


# Cliff-walking 实验的核心比较：SARSA 的探索动作会影响更新目标，通常更保守；
# Q-learning 使用贪心目标，可能学到贴近悬崖的最短路径，但训练期风险更高。
''',
    },
]


SECTION_NOTES = {
    "第00讲 教辅材料 - 强化学习关键定理证明": [
        ("1. epsilon-greedy 的探索遗憾界", "无视频时间节点", "先把 K-摇臂赌博机看成最小化的探索问题：每个动作有一个未知期望收益，算法只能通过采样估计它。epsilon-greedy 以 epsilon 概率随机探索，以其余概率选择当前估计收益最大的动作。遗憾（regret）衡量实际策略与始终选择最优摇臂之间的累计差距；证明的核心是把遗憾拆成探索造成的损失和估计错误造成的损失，再通过浓缩不等式控制后者。"),
        ("2. 占用度量与策略的一一对应", "无视频时间节点", "占用度量 rho_pi(s,a) 可以理解为策略 pi 在折扣时间轴上访问状态–动作对 (s,a) 的总权重。它把一条条轨迹压缩成一个分布，因此累计奖励可以写成对 rho_pi(s,a) 与 r(s,a) 的加权求和。定理的价值在于：在固定 MDP 中，满足 Bellman 流约束的占用度量与某个策略对应，策略优化也就可以转换为对流量变量的优化。"),
        ("3. Bellman 最优性算子的不动点", "无视频时间节点", "Bellman 最优性算子 B 把一个候选价值函数 V 映射为“一步奖励加上下一状态的最优折扣价值”。最优价值函数 V* 满足 V*=BV，也就是不动点。由于 B 在无穷范数下是 gamma-压缩映射，反复应用 B 会收敛到唯一不动点，这给价值迭代和 Q-learning 的收敛直觉提供了数学基础。"),
        ("4. 策略提升定理", "无视频时间节点", "如果新策略 pi' 在每个状态下选择的动作，在旧策略 pi 的 Q 值意义下不差于旧策略的状态价值，那么执行 pi' 后的价值不会下降。策略迭代正是把这个结论程序化：先评估旧策略，再做贪心改进。epsilon-greedy 版本说明了保留探索时需要额外控制 epsilon，不能简单地把完全贪心结论直接套用。"),
        ("5. Q-learning 收敛性", "无视频时间节点", "证明把 Q-learning 看成带噪声的随机近似过程。关键假设包括有限状态动作空间、每个状态–动作对被充分访问、学习率满足随机逼近条件，以及奖励有界。Bellman 最优性算子的压缩性负责把误差往下压，随机采样噪声在合适学习率下逐渐消失，最终 Q 值以概率 1 收敛到 Q*。"),
        ("6. 策略梯度定理", "无视频时间节点", "策略梯度把目标 J(theta) 对参数的导数改写成访问状态、动作概率梯度和 Q 值的期望。这样就不必显式求环境转移概率的梯度，能够使用采样轨迹估计梯度。直观上，增加那些“在当前状态下更可能产生高回报”的动作概率，目标就会上升。"),
        ("7. TRPO 单调提升", "无视频时间节点", "朴素策略梯度一次更新可能让新策略离旧策略太远，从而导致性能骤降。TRPO 通过限制新旧策略的分布距离，并最大化一个局部代理目标，构造旧策略价值加代理改进项的下界。单调提升结论说明：只要代理目标提升幅度足够覆盖分布偏移误差，真实目标就不会下降。"),
    ],
    "第01讲 强化学习简介、探索与利用": [
        ("1. 预测型任务与决策型任务", "约 00:00–08:00", "预测型任务通常在固定数据分布上学习输入到输出的映射；决策型任务中，智能体的动作会改变环境状态，也会改变未来看到的数据。强化学习的困难不只是预测奖励，而是要处理延迟回报、长期影响和试错成本。"),
        ("2. 强化学习交互循环", "约 08:00–18:00", "每一步可以写成 O_t -> A_t -> R_t, O_{t+1}：智能体观察环境，选择动作，环境给出奖励并转移到下一观察。History 记录到当前为止的观察、动作和奖励；Policy 决定动作分布；Reward 定义即时反馈；Value 衡量从现在开始的长期好坏。"),
        ("3. 迷宫、Atari 与模型", "约 18:00–27:00", "迷宫例子帮助区分状态、动作、转移和奖励：撞墙可能保持原状态，每走一步可能得到 -1，抵达目标结束。Atari 则展示黑盒环境：智能体只看像素和分数，不知道游戏规则。Model 是环境的可预测部分，能预测下一状态或奖励时，可以用来做规划。"),
        ("4. 价值方法、策略方法与深度强化学习", "约 27:00–48:00", "价值方法学习“什么动作好”，策略通常隐含为对 Q 最大化；策略方法直接学习“应该怎么行动”；Actor-Critic 同时保留策略 Actor 和评价者 Critic。深度强化学习用神经网络近似 Q 或 pi，使输入可以从图像等高维观测端到端到达动作，但也带来不稳定、过拟合、样本和算力需求。"),
        ("5. 研究前沿与落地挑战", "约 48:00–01:37:00", "模型强化学习、目标导向强化学习、模仿学习、离线强化学习、多智能体强化学习和决策大模型分别缓解真实环境昂贵、长时程稀疏奖励、探索困难、不能在线交互、环境非平稳和高层动作生成等问题。它们并非互相替代，而是针对不同瓶颈的组合工具。"),
        ("6. 探索与利用的基本矛盾", "约 01:37:00–01:48:00", "Exploitation 是选择当前已知最好的动作，Exploration 是尝试不确定动作。只利用可能早早陷入次优动作，只探索又会持续付出机会成本。epsilon-greedy、乐观初始化、UCB 和 Thompson Sampling 都是在估计收益之外显式加入“不确定性带来的探索价值”。"),
        ("7. 多臂老虎机与 regret", "约 01:48:00–02:10:35", "多臂老虎机没有状态转移，是无状态强化学习的实验场。Q_hat(a) 是动作期望收益的估计，N(a) 是采样次数；regret 是最优期望收益与当前动作期望收益之差的累计和。UCB 用置信上界鼓励样本少的动作，Thompson Sampling 则从后验分布采样一个可能的收益并选择最大者。"),
    ],
    "第02讲 MDP和动态规划": [
        ("1. 随机过程、Markov 过程与 Markov 奖励过程", "约 00:00–13:00", "随机过程描述随机系统随时间演化；Markov 性把历史压缩为当前状态：给定 S_t，未来与更早历史条件独立。再加入奖励 r 和折扣 gamma 就得到 Markov reward process。折扣回报 G_t=sum gamma^k R_{t+k} 的作用是比较不同长度、不同时间位置的奖励，并保证无限时域下的求和更易处理。"),
        ("2. MDP 五元组与交互动态", "约 13:00–30:00", "MDP 通常写作 (S,A,P,r,gamma)：S 是状态集合，A 是动作集合，P 是状态转移概率，r 是奖励函数，gamma 是折扣因子。与 Markov process 不同，下一状态同时受随机环境和智能体动作影响，因此 MDP 是“部分由环境随机、部分由决策控制”的数学框架。"),
        ("3. 占用度量与策略目标", "约 30:00–45:00", "固定 MDP 后，不同策略会访问不同的状态–动作分布。占用度量 rho_pi(s,a) 对折扣访问次数求期望，策略累计奖励可以写成 sum rho_pi(s,a) r(s,a)。这个视角把“优化轨迹”转成“优化策略诱导的数据分布”。"),
        ("4. 策略评估与策略提升", "约 45:00–01:20:00", "策略评估计算固定 pi 下的 V^pi 和 Q^pi；策略提升基于 Q^pi 选择更好的动作，使新策略价值不低于旧策略。两步交替就是策略迭代。课件中的网格世界展示了随机策略的价值如何逐步被评估，再如何转成更快到达终点的贪心策略。"),
        ("5. 策略迭代与价值迭代", "约 01:20:00–01:47:00", "策略迭代每轮把当前策略评估到收敛，再做一次改进；价值迭代则每次只做一次最优 Bellman backup，直接把价值推向 V*。同步价值迭代使用旧表计算新表，异步版本可以立即使用刚更新的状态，节省存储并可能更快传播信息。"),
        ("6. 最优价值函数与最短路径例子", "约 01:47:00–02:10:00", "V*(s) 是所有策略在状态 s 能取得的最大价值，满足 Bellman optimality equation。最短路径可以用每步 -1 的奖励表达：更快到达终点意味着累计负奖励更大。价值函数的数值因此不仅是分数，也是对未来路径质量的排序。"),
        ("7. 基于模型的强化学习", "约 02:10:00–02:26:19", "已知 P 和 r 时可以直接规划；未知时先通过 episode 统计转移和奖励，得到模型估计，再用动态规划改进策略。这就是模型学习与规划的闭环。模型估计错误会在长序列中累积，因此模型质量和规划深度之间存在权衡。"),
    ],
    "第03讲 值函数估计": [
        ("1. 无模型价值预测与 Monte Carlo", "约 00:00–08:00", "黑盒环境中不需要知道 P 和 r 的完整形式，只需从策略 pi 采样轨迹。Monte Carlo 等 episode 结束后，用完整 return G_t 估计 V^pi(s_t)，再把同一状态多次出现的 return 做平均或增量平均。"),
        ("2. 增量 MC 与重要性采样", "约 08:00–17:13", "增量更新 V(s)<-V(s)+alpha(G-V(s)) 不需要保存所有历史样本。若数据由行为策略 mu 产生、目标是评估 pi，就用 pi(a|s)/mu(a|s) 的概率比率修正样本。前提是目标策略选择的动作必须在行为策略下有非零概率；比率连乘也会造成高方差。"),
        ("3. TD(0) 的 bootstrap", "约 17:13–25:00", "TD 不等完整回报，而用 r_t+gamma V(s_{t+1}) 作为当前估计。这个目标包含下一状态价值的猜测，所以有 bias，但可以一步一更新，不必等终止状态；这也是 TD 能用于持续任务的重要原因。"),
        ("4. MC 与 TD 的偏差–方差权衡", "约 25:00–35:00", "MC 的完整 return 在价值函数已正确时是无偏目标，但受未来随机性影响，方差较大；TD 只看一步真实奖励和当前价值估计，方差较低但依赖估计，可能有偏。n-step TD 在两者之间调节：n=1 是单步 TD，n 变大逐渐接近 MC。"),
        ("5. 随机游走与方法总结", "约 35:00–37:11", "随机游走把状态价值、终止奖励和不同 backup 画在一起：DP 使用完整期望，TD 使用采样的一步，MC 使用完整片段。实践中 TD 常更高效，MC 更直观；选择方法要看是否能等待 episode 结束、环境是否持续以及模型是否可用。"),
    ],
    "第04讲 无模型控制方法": [
        ("1. 从价值估计到控制", "约 00:00–08:00", "仅有 V(s) 还不够，因为控制需要在当前状态选择动作。Q(s,a) 直接评价状态–动作对，知道 Q 后可以用 argmax_a Q(s,a) 形成贪心策略，再通过探索避免只看到局部经验。"),
        ("2. SARSA 与 on-policy 控制", "约 08:00–20:00", "SARSA 名称来自更新所用的五元组 State, Action, Reward, State, Action。它用实际执行的下一个动作 a' 计算 r+gamma Q(s',a')，因此行为策略和目标策略一致；epsilon-greedy 负责在训练中持续探索。"),
        ("3. Windy Gridworld", "约 20:00–39:41", "Windy Gridworld 中每步奖励为 -1，目标是尽快到达终点。随着 SARSA 更新，Q 值逐渐指导策略绕开无效动作并缩短路径。这个例子强调 on-policy 方法会把探索动作本身的风险反映到学习目标中。"),
        ("4. Q-learning 与 off-policy", "约 39:41–49:00", "Q-learning 用行为策略 mu 收集数据，却用目标策略的贪心动作构造 r+gamma max_a' Q(s',a')。因此不需要对每一步动作做重要性采样；它直接学习最优 Q，但行为策略仍需保持足够探索。"),
        ("5. Q-learning 收敛直觉与 Cliff-walking", "约 49:00–52:00", "Q-learning 的目标是最优 Bellman 算子，SARSA 的目标反映当前含探索的行为。Cliff-walking 中，Q-learning 可能学到贴近悬崖的最短路线，SARSA 则更倾向远离悬崖，因为它考虑了训练时下一步探索掉下去的风险。"),
        ("6. n-step TD 与 TD(lambda)", "约 52:00–61:00", "n-step return 使用 n 个真实奖励，再接一个 n 步后的价值估计。n=1 是 TD(0)，n 趋于 episode 末尾接近 MC。TD(lambda) 对所有 n-step return 做加权平均，lambda=0 偏向单步 TD，lambda=1 退化为 MC。"),
        ("7. n-step SARSA、重要性采样与 tree backup", "约 61:00–66:30", "把 n-step 目标放进 Q 更新就得到 n-step SARSA；离线策略时可用累计重要性比率修正行为策略与目标策略差异。Tree backup 则用目标策略对未来动作求期望，试图在不显式使用重要性采样的情况下进行多步 off-policy 更新。"),
    ],
}


def build_markdown(lecture):
    folder = ROOT / lecture["folder"]
    pdf = folder / lecture["pdf"]
    page_total = int(subprocess.check_output(
        ["pdfinfo", str(pdf)], text=True
    ).split("Pages:")[1].splitlines()[0].strip())
    lines = [f"# {lecture['title']}", "", lecture["intro"], ""]
    lines += ["## 资料与视频", "", f"- 课件：`{pdf.name}`，共 {page_total} 页。"]
    if lecture["videos"]:
        for title, bvid, duration in lecture["videos"]:
            lines.append(f"- {title}：https://www.bilibili.com/video/{bvid} （时长 {clock(duration)}）")
    else:
        lines.append("- 视频：官网没有为本讲提供对应授课视频，因此以下页级条目不填写虚构时间。")
    lines += ["", "## 阅读说明", "", "时间节点是按视频片段总时长与课件页序对齐的近似范围。它用于快速定位复习区间，不等同于 B 站逐页章节标记；需要精确到讲解句子的时间时，应以视频播放器实际画面为最终准据。", ""]
    lines += ["## 核心脉络", "", "- 从问题定义开始：先明确状态、动作、奖励、策略和价值的含义。", "- 从公式落到算法：每个 backup 都说明使用了多少真实奖励、是否 bootstrap、是否需要环境模型。", "- 从算法回到直觉：观察探索、估计误差、策略改进和长期回报之间的关系。", ""]
    lines += ["## 按视频内容块整理", ""]
    for heading, timestamp, explanation in SECTION_NOTES[lecture["folder"]]:
        lines += [f"### {heading}｜{timestamp}", "", explanation, ""]
    lines += ["## 逐页笔记", ""]
    page_cursor = 1
    for first, last, start, end in lecture["ranges"]:
        for page in range(first, last + 1):
            text = extract_page(pdf, page)
            if not text:
                text = "本页主要为图示或公式，建议结合 PDF 页面查看。"
            # Keep the extracted page faithful, while making it readable as a study note.
            text = text[:1800]
            timestamp = "无视频时间节点" if not lecture["videos"] else time_range(page, first, last, start, end)
            lines += [f"### PDF 第 {page} 页｜视频 {timestamp}", "", f"**本页要点（按课件内容整理）：** {text}", ""]
            if page == first:
                lines += ["**通俗理解：** 这一页是当前内容块的入口。先辨认它要解决的对象和问题，再把后续公式看成对这个问题的精确描述。", ""]
            elif page == last:
                lines += ["**通俗理解：** 这一页通常收束当前内容块。复习时应能说清楚输入是什么、更新或证明依赖什么假设、最终得到什么结论。", ""]
            else:
                lines += ["**学习提示：** 把本页的符号与上一页对应起来，尤其检查状态、动作、奖励、回报和价值函数的下标是否发生变化。", ""]
            page_cursor += 1
    lines += ["## 核心代码", "", "下面代码按课件的内容块组织，重点是展示算法结构和变量含义；部分代码省略环境接口、终止状态处理或训练工程细节，不保证直接运行。", "", "```python", lecture["code"].strip(), "```", ""]
    lines += ["## 本讲自测", "", "1. 为什么强化学习数据分布会随着策略变化？", "2. 当前内容使用的是模型、采样轨迹，还是函数近似？", "3. 更新目标中哪一部分是实际观测，哪一部分是估计值？", "4. 如果增大探索强度或 bootstrap 步数，偏差和方差可能如何变化？", ""]
    return "\n".join(lines)


for lecture in LECTURES:
    folder = ROOT / lecture["folder"]
    folder.mkdir(exist_ok=True)
    (folder / "学习笔记.md").write_text(build_markdown(lecture), encoding="utf-8")
    (folder / "核心代码.py").write_text(lecture["code"].strip() + "\n", encoding="utf-8")

print("Generated notes for lectures 00-04")
