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
