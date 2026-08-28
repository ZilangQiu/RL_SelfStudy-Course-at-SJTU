# 第 1 讲：多臂老虎机与探索-利用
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
