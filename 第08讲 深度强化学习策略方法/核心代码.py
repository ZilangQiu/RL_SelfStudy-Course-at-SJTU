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
