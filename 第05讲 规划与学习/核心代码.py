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
