# 第 2 讲：有限 MDP、策略评估、策略迭代和价值迭代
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
