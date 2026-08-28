# 第 4 讲：SARSA、Q-learning 和 n-step 控制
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
