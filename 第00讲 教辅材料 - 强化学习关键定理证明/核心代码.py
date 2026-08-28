# 第 0 讲：定理对应的教学代码骨架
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
