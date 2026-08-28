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
