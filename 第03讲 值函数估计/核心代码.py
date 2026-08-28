# 第 3 讲：MC、重要性采样和 TD(0)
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
