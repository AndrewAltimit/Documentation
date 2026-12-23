---
layout: docs
title: "AI: Reinforcement Learning"
description: "Learning behaviour from reward: Markov decision processes, value iteration, temporal-difference and Q-learning, policy gradients and PPO, model-based and offline RL, and how the same ideas train language models."
permalink: /docs/technology/ai/reinforcement-learning.html
---

**Reinforcement learning (RL)** learns *behaviour* from interaction. An **agent** acts in an **environment**, sees what happens, and receives a number, the **reward**. Nobody tells it the correct action. The goal is a **policy**, a rule for choosing actions, that collects as much reward as possible over time.

This page builds the subject from one idea, that the value of a situation can be computed from the values of the situations it leads to. Planning, Q-learning, PPO and the training of reasoning models are all ways of using it. The standard textbook is Sutton and Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) (2nd ed., 2018), free online; its authors received the 2024 ACM Turing Award.

## The Reinforcement Learning Problem

At each step $t$ the agent observes state $s_t$ and chooses action $a_t \sim \pi(\cdot \mid s_t)$. The environment returns reward $r_{t+1}$ and next state $s_{t+1}$. What the agent wants is not the next reward but the **return**: all future reward, with later amounts counting for less.

<figure class="fig">
<svg viewBox="0 0 720 212" role="img" aria-label="A five-step trajectory with rewards 0, 0, minus 1, 0 and 5, and the discounted return from each state">
  <defs><marker id="rl-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <circle class="w1" cx="50" cy="80" r="24"/>
  <text class="ti" x="50" y="85" text-anchor="middle">s<tspan dy="4" font-size="11">0</tspan></text>
  <path class="edge" d="M75.0 80.0L148.0 80.0" marker-end="url(#rl-a)"/>
  <text class="ti" x="112" y="68" text-anchor="middle">a<tspan dy="4" font-size="11">0</tspan></text>
  <text class="t2" x="112" y="104" text-anchor="middle">reward 0</text>
  <rect class="box" x="18.0" y="140.0" width="64.0" height="30.0" rx="4"/>
  <text class="tm" x="50" y="160" text-anchor="middle">2.47</text>
  <path class="edge dash" d="M140.0 155.0L86.0 155.0" marker-end="url(#rl-a)"/>
  <circle class="w1" cx="174" cy="80" r="24"/>
  <text class="ti" x="174" y="85" text-anchor="middle">s<tspan dy="4" font-size="11">1</tspan></text>
  <path class="edge" d="M199.0 80.0L272.0 80.0" marker-end="url(#rl-a)"/>
  <text class="ti" x="236" y="68" text-anchor="middle">a<tspan dy="4" font-size="11">1</tspan></text>
  <text class="t2" x="236" y="104" text-anchor="middle">reward 0</text>
  <rect class="box" x="142.0" y="140.0" width="64.0" height="30.0" rx="4"/>
  <text class="tm" x="174" y="160" text-anchor="middle">2.75</text>
  <path class="edge dash" d="M264.0 155.0L210.0 155.0" marker-end="url(#rl-a)"/>
  <circle class="w1" cx="298" cy="80" r="24"/>
  <text class="ti" x="298" y="85" text-anchor="middle">s<tspan dy="4" font-size="11">2</tspan></text>
  <path class="edge" d="M323.0 80.0L396.0 80.0" marker-end="url(#rl-a)"/>
  <text class="ti" x="360" y="68" text-anchor="middle">a<tspan dy="4" font-size="11">2</tspan></text>
  <text class="th" x="360" y="104" text-anchor="middle">reward −1</text>
  <rect class="box" x="266.0" y="140.0" width="64.0" height="30.0" rx="4"/>
  <text class="tm" x="298" y="160" text-anchor="middle">3.05</text>
  <path class="edge dash" d="M388.0 155.0L334.0 155.0" marker-end="url(#rl-a)"/>
  <circle class="w1" cx="422" cy="80" r="24"/>
  <text class="ti" x="422" y="85" text-anchor="middle">s<tspan dy="4" font-size="11">3</tspan></text>
  <path class="edge" d="M447.0 80.0L520.0 80.0" marker-end="url(#rl-a)"/>
  <text class="ti" x="484" y="68" text-anchor="middle">a<tspan dy="4" font-size="11">3</tspan></text>
  <text class="t2" x="484" y="104" text-anchor="middle">reward 0</text>
  <rect class="box" x="390.0" y="140.0" width="64.0" height="30.0" rx="4"/>
  <text class="tm" x="422" y="160" text-anchor="middle">4.50</text>
  <path class="edge dash" d="M512.0 155.0L458.0 155.0" marker-end="url(#rl-a)"/>
  <circle class="w1" cx="546" cy="80" r="24"/>
  <text class="ti" x="546" y="85" text-anchor="middle">s<tspan dy="4" font-size="11">4</tspan></text>
  <path class="edge" d="M571.0 80.0L644.0 80.0" marker-end="url(#rl-a)"/>
  <text class="ti" x="608" y="68" text-anchor="middle">a<tspan dy="4" font-size="11">4</tspan></text>
  <text class="th" x="608" y="104" text-anchor="middle">reward +5</text>
  <rect class="box" x="514.0" y="140.0" width="64.0" height="30.0" rx="4"/>
  <text class="tm" x="546" y="160" text-anchor="middle">5.00</text>
  <circle class="hot" cx="670" cy="80" r="24"/>
  <text x="670" y="85" text-anchor="middle">end</text>
  <text class="t2" x="18" y="28">Time runs left to right: state, action, reward, next state</text>
  <text class="t2" x="18" y="200">Return from each state, computed right to left: reward + 0.9 × the return after it</text>
</svg>
<figcaption>One episode with γ = 0.9. The first two actions earned nothing themselves, yet they are credited with 2.47 and 2.75 because of what followed. The penalty of −1 does not stop the state before it from being worth 3.05.</figcaption>
</figure>

Three difficulties set RL apart from supervised learning:

- **Credit assignment.** A reward may arrive long after the actions that caused it. A chess move can decide the game twenty moves later, and the agent has to work out which earlier actions deserve the credit. The figure shows the basic answer: credit flows backward through the return.
- **Exploration versus exploitation.** To find better behavior the agent must try actions whose value it does not yet know. To collect reward it must use what it already knows. Exploiting too much locks in a mediocre strategy, and exploring too much wastes reward.
- **Non-stationary data.** The agent's own policy determines which states it visits, so every policy update changes the data distribution it trains on.

## Markov Decision Processes

The standard formal model is the **Markov decision process (MDP)**, a tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$:

| Symbol | Meaning |
|--------|---------|
| $\mathcal{S}$ | State space |
| $\mathcal{A}$ | Action space, either discrete or continuous |
| $P(s' \mid s, a)$ | Transition probability of reaching $s'$ after taking action $a$ in state $s$ |
| $R(s, a)$ | Expected immediate reward |
| $\gamma \in [0, 1)$ | Discount factor ($\gamma = 1$ is allowed in episodic tasks) |

The **Markov property** requires the future to depend only on the current state and action, not on the full history:

$$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots) = P(s_{t+1} \mid s_t, a_t).$$

When the agent sees only a partial or noisy observation of the state, the problem is a **partially observable MDP (POMDP)**. It is usually handled by keeping a belief state, or in deep RL by feeding a history of observations into a recurrent network or transformer. Frame stacking in Atari agents is a crude form of this.

### Returns and Discounting

The **return** is the discounted sum of future rewards:

$$G_t = \sum_{k=0}^{\infty} \gamma^k \, r_{t+k+1} = r_{t+1} + \gamma\, G_{t+1}.$$

With $\gamma < 1$ and bounded rewards, $|G_t| \le r_{\max}/(1-\gamma)$, so the return stays finite. The discount also sets an effective horizon of about $1/(1-\gamma)$ steps. $\gamma = 0.99$ looks roughly 100 steps ahead, and values between 0.9 and 0.999 are typical. The recursive form $G_t = r_{t+1} + \gamma G_{t+1}$ underlies everything that follows.

### Policies, Value Functions, and Advantage

A **policy** $\pi(a \mid s)$ maps states to distributions over actions. It is the agent's behavior. Policies are compared using **value functions**:

$$V^\pi(s) = \mathbb{E}_\pi\!\left[ G_t \mid s_t = s \right], \qquad Q^\pi(s, a) = \mathbb{E}_\pi\!\left[ G_t \mid s_t = s, \, a_t = a \right].$$

$V^\pi$ scores a state, and $Q^\pi$ scores taking action $a$ first and following $\pi$ afterwards. Their difference is the **advantage**,

$$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s),$$

which measures how much better $a$ is than the policy's average action in $s$. Most modern policy-gradient methods are built around estimating it.

### The Bellman Equations

Splitting the return into the immediate reward plus the discounted value of the next state gives the **Bellman expectation equations**:

$$V^\pi(s) = \sum_{a} \pi(a \mid s) \sum_{s'} P(s' \mid s, a)\left[ R(s, a) + \gamma \, V^\pi(s') \right],$$

$$Q^\pi(s, a) = \sum_{s'} P(s' \mid s, a)\left[ R(s, a) + \gamma \sum_{a'} \pi(a' \mid s')\, Q^\pi(s', a') \right].$$

Every finite MDP has at least one deterministic **optimal policy** $\pi^*$ that is best in every state simultaneously. Its value functions satisfy the **Bellman optimality equations**, which replace the average over actions with a max:

$$V^*(s) = \max_{a} \sum_{s'} P(s' \mid s, a)\left[ R(s, a) + \gamma \, V^*(s') \right],$$

$$Q^*(s, a) = \sum_{s'} P(s' \mid s, a)\left[ R(s, a) + \gamma \max_{a'} Q^*(s', a') \right].$$

Once $Q^*$ is known, the optimal policy is greedy: $\pi^*(s) = \arg\max_a Q^*(s, a)$. The algorithms below differ in how they approximate these equations: with or without a model, with exact expectations or samples, and with tables or neural networks.

## Dynamic Programming

When $P$ and $R$ are known, the Bellman equations can be solved by **dynamic programming (DP)**. DP needs a full model and sweeps the entire state space, so it only applies to small problems. It is still the conceptual basis of every other method here.

**Policy evaluation** computes $V^\pi$ by applying the Bellman expectation equation as an update until it converges:

$$V_{k+1}(s) \leftarrow \sum_{a} \pi(a \mid s) \sum_{s'} P(s' \mid s, a)\left[ R(s, a) + \gamma \, V_k(s') \right].$$

Each sweep shrinks the largest error by at least a factor $\gamma$ (the Bellman operator is a $\gamma$-contraction in the max-norm), so the iteration converges to $V^\pi$ from any starting point. The guarantee also says how slow it can be: cutting an error of 1 to 0.001 takes at most 66 sweeps at $\gamma = 0.9$ and 688 at $\gamma = 0.99$.

**Policy iteration** alternates evaluation with **greedy improvement**, $\pi'(s) = \arg\max_a \sum_{s'} P(s' \mid s, a)\left[R(s,a) + \gamma V^\pi(s')\right]$. The **policy improvement theorem** guarantees $V^{\pi'} \ge V^\pi$ in every state. Since there are finitely many deterministic policies, the process reaches $\pi^*$ after a finite number of rounds.

**Value iteration** combines the two steps. Each sweep applies the optimality operator once, without waiting for evaluation to converge:

$$V_{k+1}(s) \leftarrow \max_{a} \sum_{s'} P(s' \mid s, a)\left[ R(s, a) + \gamma \, V_k(s') \right].$$

<figure class="fig">
<svg viewBox="0 0 720 232" role="img" aria-label="Value iteration on a corridor: values spread one cell further from the goal with each sweep">
  <text x="100" y="36" text-anchor="end">Start</text>
  <rect class="box" x="116.0" y="14.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="156" y="36" text-anchor="middle">0.00</text>
  <rect class="box" x="200.0" y="14.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="240" y="36" text-anchor="middle">0.00</text>
  <rect class="box" x="284.0" y="14.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="324" y="36" text-anchor="middle">0.00</text>
  <rect class="box" x="368.0" y="14.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="408" y="36" text-anchor="middle">0.00</text>
  <rect class="box" x="452.0" y="14.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="492" y="36" text-anchor="middle">0.00</text>
  <rect class="box" x="536.0" y="14.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="576" y="36" text-anchor="middle">0.00</text>
  <rect class="hot" x="620.0" y="14.0" width="80.0" height="34.0" rx="3"/>
  <text x="660" y="36" text-anchor="middle">goal +1</text>
  <text x="100" y="80" text-anchor="end">Sweep 1</text>
  <rect class="box" x="116.0" y="58.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="156" y="80" text-anchor="middle">0.00</text>
  <rect class="box" x="200.0" y="58.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="240" y="80" text-anchor="middle">0.00</text>
  <rect class="box" x="284.0" y="58.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="324" y="80" text-anchor="middle">0.00</text>
  <rect class="box" x="368.0" y="58.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="408" y="80" text-anchor="middle">0.00</text>
  <rect class="box" x="452.0" y="58.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="492" y="80" text-anchor="middle">0.00</text>
  <rect class="w1" x="536.0" y="58.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="576" y="80" text-anchor="middle">1.00</text>
  <rect class="hot" x="620.0" y="58.0" width="80.0" height="34.0" rx="3"/>
  <text x="660" y="80" text-anchor="middle">goal +1</text>
  <text x="100" y="124" text-anchor="end">Sweep 2</text>
  <rect class="box" x="116.0" y="102.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="156" y="124" text-anchor="middle">0.00</text>
  <rect class="box" x="200.0" y="102.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="240" y="124" text-anchor="middle">0.00</text>
  <rect class="box" x="284.0" y="102.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="324" y="124" text-anchor="middle">0.00</text>
  <rect class="box" x="368.0" y="102.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="408" y="124" text-anchor="middle">0.00</text>
  <rect class="w1" x="452.0" y="102.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="492" y="124" text-anchor="middle">0.90</text>
  <rect class="w1" x="536.0" y="102.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="576" y="124" text-anchor="middle">1.00</text>
  <rect class="hot" x="620.0" y="102.0" width="80.0" height="34.0" rx="3"/>
  <text x="660" y="124" text-anchor="middle">goal +1</text>
  <text x="100" y="168" text-anchor="end">Sweep 3</text>
  <rect class="box" x="116.0" y="146.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="156" y="168" text-anchor="middle">0.00</text>
  <rect class="box" x="200.0" y="146.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="240" y="168" text-anchor="middle">0.00</text>
  <rect class="box" x="284.0" y="146.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="324" y="168" text-anchor="middle">0.00</text>
  <rect class="w1" x="368.0" y="146.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="408" y="168" text-anchor="middle">0.81</text>
  <rect class="w1" x="452.0" y="146.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="492" y="168" text-anchor="middle">0.90</text>
  <rect class="w1" x="536.0" y="146.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="576" y="168" text-anchor="middle">1.00</text>
  <rect class="hot" x="620.0" y="146.0" width="80.0" height="34.0" rx="3"/>
  <text x="660" y="168" text-anchor="middle">goal +1</text>
  <text class="th" x="100" y="212" text-anchor="end">Sweep 6</text>
  <rect class="w1" x="116.0" y="190.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="156" y="212" text-anchor="middle">0.59</text>
  <rect class="w1" x="200.0" y="190.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="240" y="212" text-anchor="middle">0.66</text>
  <rect class="w1" x="284.0" y="190.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="324" y="212" text-anchor="middle">0.73</text>
  <rect class="w1" x="368.0" y="190.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="408" y="212" text-anchor="middle">0.81</text>
  <rect class="w1" x="452.0" y="190.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="492" y="212" text-anchor="middle">0.90</text>
  <rect class="w1" x="536.0" y="190.0" width="80.0" height="34.0" rx="3"/>
  <text class="tm" x="576" y="212" text-anchor="middle">1.00</text>
  <rect class="hot" x="620.0" y="190.0" width="80.0" height="34.0" rx="3"/>
  <text x="660" y="212" text-anchor="middle">goal +1</text>
</svg>
<figcaption>A corridor in which only entering the goal pays, with γ = 0.9. Each sweep carries information one cell further back. After six sweeps every cell holds 0.9 to the power of its distance minus one, and nothing changes any more.</figcaption>
</figure>

Sutton and Barto call this interplay **generalized policy iteration (GPI)**. The value estimate is moved toward the current policy's true value, and the policy is moved toward being greedy with respect to the value estimate. Nearly every RL algorithm, including actor-critic methods and PPO, is a version of GPI.

```python
import numpy as np

def value_iteration(P, R, gamma=0.99, tol=1e-8):
    """P[s, a, s'] = transition probabilities, R[s, a] = expected reward.
    Returns the optimal state values and a greedy (optimal) policy."""
    V = np.zeros(P.shape[0])
    while True:
        Q = R + gamma * P @ V          # (S, A, S) @ (S,) -> (S, A)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            return V_new, Q.argmax(axis=1)
        V = V_new
```

The stopping test compares successive sweeps, not the distance to the answer. The remaining error is at most $\gamma/(1-\gamma)$ times the last change, so with $\gamma = 0.99$ it can be 99 times `tol`.

The lab runs value iteration on a small grid, and two learning algorithms from the next section on the same grid. Entering the goal pays +1, a pit −1, and every step costs 0.02.

{% include lab.html id="gridworld" title="Planning and learning on a grid" caption="Watch values spread out from the goal until the arrows settle. Then raise the slip chance from 0 to 10%: the best route leaves the edge of the pits and takes the long way round. Switch to Q-learning, which is not told the rules, and see how many episodes it needs for what planning finds in a few sweeps. With no slipping, compare it with SARSA, which usually prefers the detour because it allows for its own random moves. Click cells to redraw the map." %}

The rest of RL removes DP's two requirements. It learns from **sampled experience** instead of a known model, and it uses **function approximation** so that learning generalizes across states instead of storing one table entry per state.

## Model-Free Prediction and Control

### Monte Carlo and Temporal-Difference Learning

**Monte Carlo (MC)** methods estimate values by averaging the returns actually observed at the end of complete episodes. **Temporal-difference (TD)** learning, the central idea of RL, updates an estimate from *other* estimates (bootstrapping) without waiting for the episode to end. TD(0) moves $V(s_t)$ toward a one-step target:

$$V(s_t) \leftarrow V(s_t) + \alpha\big[ \underbrace{r_{t+1} + \gamma\, V(s_{t+1})}_{\text{TD target}} - V(s_t) \big].$$

The bracketed term is the **TD error** $\delta_t$, the gap between the prediction and the bootstrapped target. (The firing of dopamine neurons closely resembles a TD error; Schultz, Dayan and Montague, 1997.)

| | Monte Carlo | TD(0) | $n$-step TD / TD($\lambda$) |
|---|---|---|---|
| Target | Full return $G_t$ | $r_{t+1} + \gamma V(s_{t+1})$ | $n$ real rewards, then bootstrap; or a $\lambda$-weighted mix |
| Bias | Unbiased | Biased by the current estimate | Tunable |
| Variance | High | Low | Tunable |
| Needs episode end | Yes | No; learns online | After $n$ steps |

<figure class="fig">
<svg viewBox="0 0 720 296" role="img" aria-label="Error against step size for one-step TD, 4-step, 16-step and Monte Carlo updates; 4-step reaches the lowest error">
  <path class="grid" d="M70.0 250.0L630.0 250.0"/>
  <text class="t2" x="62" y="254" text-anchor="end">0.2</text>
  <path class="grid" d="M70.0 195.0L630.0 195.0"/>
  <text class="t2" x="62" y="199" text-anchor="end">0.3</text>
  <path class="grid" d="M70.0 140.0L630.0 140.0"/>
  <text class="t2" x="62" y="144" text-anchor="end">0.4</text>
  <path class="grid" d="M70.0 85.0L630.0 85.0"/>
  <text class="t2" x="62" y="89" text-anchor="end">0.5</text>
  <path class="grid" d="M70.0 30.0L630.0 30.0"/>
  <text class="t2" x="62" y="34" text-anchor="end">0.6</text>
  <text class="t2" x="70" y="268" text-anchor="middle">0.0</text>
  <text class="t2" x="182" y="268" text-anchor="middle">0.2</text>
  <text class="t2" x="294" y="268" text-anchor="middle">0.4</text>
  <text class="t2" x="406" y="268" text-anchor="middle">0.6</text>
  <text class="t2" x="518" y="268" text-anchor="middle">0.8</text>
  <text class="t2" x="630" y="268" text-anchor="middle">1.0</text>
  <text class="t2" x="350" y="288" text-anchor="middle">step size α</text>
  <text class="t2" x="16" y="14">Average error of the values</text>
  <path class="s1" d="M70.0 58.8L98.0 70.8L126.0 81.6L154.0 91.5L182.0 100.8L210.0 109.5L238.0 117.8L266.0 125.5L294.0 132.9L322.0 139.8L350.0 146.2L378.0 152.0L406.0 157.3L434.0 161.8L462.0 165.5L490.0 168.1L518.0 169.4L546.0 169.0L574.0 166.3L602.0 160.2L630.0 145.7"/>
  <circle class="f1" cx="518.0" cy="169.4" r="4"/>
  <path class="s2" d="M70.0 58.8L98.0 99.6L126.0 132.9L154.0 160.2L182.0 182.0L210.0 198.4L238.0 208.8L266.0 213.2L294.0 213.1L322.0 209.6L350.0 203.8L378.0 196.3L406.0 187.6L434.0 177.8L462.0 167.2L490.0 155.7L518.0 143.3L546.0 129.5L574.0 114.0L602.0 96.0L630.0 74.2"/>
  <circle class="f2" cx="266.0" cy="213.2" r="4"/>
  <path class="s3" d="M70.0 58.8L98.0 149.1L126.0 183.4L154.0 188.2L182.0 180.5L210.0 168.4L238.0 155.2L266.0 142.1L294.0 129.6L322.0 117.6L350.0 106.2L378.0 95.4L406.0 85.0L434.0 75.0L462.0 65.3L490.0 55.7L518.0 46.0L546.0 36.2L574.0 26.0"/>
  <circle class="f3" cx="154.0" cy="188.2" r="4"/>
  <path class="s4" d="M70.0 58.8L98.0 77.3L126.0 45.1"/>
  <circle class="f4" cx="98.0" cy="77.3" r="4"/>
  <text x="532" y="189">n = 1 (TD)</text>
  <text x="258" y="233">n = 4</text>
  <text x="134" y="208">n = 16</text>
  <text x="132" y="57">Monte Carlo</text>
</svg>
<figcaption>Estimating the values of a 19-state random walk from only ten episodes (Sutton and Barto, figure 7.2, recomputed; 60 runs). Dots mark the best step size. Four real rewards followed by a bootstrap beat both extremes.</figcaption>
</figure>

TD($\lambda$) blends all lengths at once instead of picking one. The same trade-off returns in deep RL as $n$-step returns and generalized advantage estimation.

### Q-Learning and SARSA

**Q-learning** (Watkins, 1989) is an *off-policy* TD control algorithm. It bootstraps on the best next action, so it learns $Q^*$ whatever policy generated the data:

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha\left[ r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right].$$

**SARSA** is the *on-policy* counterpart. It bootstraps on the action $a_{t+1}$ it actually takes next, so it learns the value of the exploring policy it follows.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 238" role="img" aria-label="Cliff walking: Q-learning runs along the cliff edge, SARSA takes the top row; SARSA earns more reward during learning">
  <rect class="box" x="16.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="43.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="70.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="97.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="124.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="151.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="178.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="205.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="232.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="259.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="286.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="313.0" y="58.0" width="27.0" height="27.0"/>
  <rect class="box" x="16.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="43.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="70.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="97.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="124.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="151.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="178.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="205.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="232.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="259.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="286.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="313.0" y="85.0" width="27.0" height="27.0"/>
  <rect class="box" x="16.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="43.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="70.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="97.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="124.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="151.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="178.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="205.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="232.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="259.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="286.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="box" x="313.0" y="112.0" width="27.0" height="27.0"/>
  <rect class="hot" x="16.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="43.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="70.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="97.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="124.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="151.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="178.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="205.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="232.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="259.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="w2" x="286.0" y="139.0" width="27.0" height="27.0"/>
  <rect class="hot" x="313.0" y="139.0" width="27.0" height="27.0"/>
  <text class="t2" x="178" y="157" text-anchor="middle">cliff: −100, back to start</text>
  <text class="th" x="30" y="157" text-anchor="middle">S</text>
  <text class="th" x="326" y="157" text-anchor="middle">G</text>
  <path class="s1" d="M32.5 141.7L32.5 125.5L323.5 125.5L323.5 140.3"/>
  <path class="s2 dash" d="M24.5 141.7L24.5 71.5L331.5 71.5L331.5 140.3"/>
  <text class="t2" x="124" y="121">Q-learning, 13 moves</text>
  <text class="t2" x="113" y="86">SARSA, 17 moves</text>
  <text class="th" x="16" y="30">Typical greedy route after 500 episodes</text>
  <text class="th" x="400" y="30">Reward per episode while learning</text>
  <path class="grid" d="M410.0 176.7L700.0 176.7"/>
  <text class="t2" x="403" y="181" text-anchor="end">−100</text>
  <path class="grid" d="M410.0 143.5L700.0 143.5"/>
  <text class="t2" x="403" y="148" text-anchor="end">−75</text>
  <path class="grid" d="M410.0 110.4L700.0 110.4"/>
  <text class="t2" x="403" y="114" text-anchor="end">−50</text>
  <path class="grid" d="M410.0 77.2L700.0 77.2"/>
  <text class="t2" x="403" y="81" text-anchor="end">−25</text>
  <path class="grid" d="M410.0 44.0L700.0 44.0"/>
  <text class="t2" x="403" y="48" text-anchor="end">0</text>
  <text class="t2" x="410" y="210" text-anchor="middle">0</text>
  <text class="t2" x="555" y="210" text-anchor="middle">250</text>
  <text class="t2" x="700" y="210" text-anchor="middle">500</text>
  <text class="t2" x="555" y="228" text-anchor="middle">episode</text>
  <path class="s1" d="M412.9 187.3L418.7 158.9L424.5 125.8L430.3 117.8L436.1 107.2L441.9 109.6L447.7 109.1L453.5 107.2L459.3 108.5L465.1 109.5L470.9 109.5L476.7 108.4L482.5 109.4L488.3 107.6L494.1 111.1L499.9 109.8L505.7 110.1L511.5 110.7L517.3 111.6L523.1 110.0L528.9 110.2L534.7 106.4L540.5 110.0L546.3 107.8L552.1 111.7L557.9 107.4L563.7 111.0L569.5 112.1L575.3 110.6L581.1 110.0L586.9 113.8L592.7 110.3L598.5 107.8L604.3 111.7L610.1 109.3L615.9 111.3L621.7 109.6L627.5 111.1L633.3 114.1L639.1 113.3L644.9 109.3L650.7 111.4L656.5 111.4L662.3 109.9L668.1 112.1L673.9 110.9L679.7 110.6L685.5 112.5L691.3 112.0L697.1 112.4"/>
  <path class="s2" d="M412.9 187.3L418.7 150.4L424.5 119.2L430.3 103.4L436.1 96.6L441.9 92.8L447.7 88.7L453.5 89.2L459.3 85.4L465.1 86.0L470.9 86.4L476.7 85.1L482.5 83.1L488.3 82.3L494.1 83.4L499.9 80.9L505.7 83.0L511.5 81.3L517.3 83.1L523.1 84.6L528.9 82.3L534.7 80.2L540.5 82.0L546.3 82.3L552.1 82.9L557.9 81.6L563.7 79.1L569.5 79.7L575.3 80.5L581.1 79.4L586.9 80.4L592.7 78.7L598.5 81.9L604.3 80.7L610.1 80.8L615.9 82.5L621.7 80.0L627.5 80.3L633.3 78.0L639.1 79.6L644.9 78.6L650.7 78.7L656.5 78.6L662.3 78.9L668.1 79.5L673.9 78.9L679.7 82.0L685.5 81.9L691.3 79.3L697.1 80.8"/>
  <text x="700" y="71" text-anchor="end">SARSA</text>
  <text x="700" y="130" text-anchor="end">Q-learning</text>
</svg>
<figcaption>Cliff walking (Sutton and Barto, example 6.6), recomputed with ε = 0.1 and step size 0.5, averaged over 300 runs. Q-learning finds the shorter route but earns about −51 per episode, because its random moves next to the edge are fatal. SARSA accounts for its own clumsiness and earns about −27.</figcaption>
</figure>

Neither is wrong. Q-learning answers "what is best if I later stop exploring?", SARSA "what is best given how I behave now?" If $\varepsilon$ is reduced to zero over time, both reach the optimal route.

The example below uses the current [Gymnasium](https://gymnasium.farama.org/) API (the maintained successor to OpenAI Gym; 1.x series). Gymnasium separates `terminated` (the episode really ended, so the future value is zero) from `truncated` (a time limit cut the episode off, so the agent should still bootstrap). Treating the two the same is a common bug.

```python
import gymnasium as gym
import numpy as np

env = gym.make("FrozenLake-v1", is_slippery=True)
Q = np.zeros((env.observation_space.n, env.action_space.n))
alpha, gamma, epsilon = 0.1, 0.99, 0.1
rng = np.random.default_rng(0)

for episode in range(20_000):
    s, _ = env.reset(seed=episode)
    done = False
    while not done:
        # epsilon-greedy behavior policy
        a = env.action_space.sample() if rng.random() < epsilon else int(np.argmax(Q[s]))
        s_next, r, terminated, truncated, _ = env.step(a)
        # Off-policy target: bootstrap on the greedy next action unless the episode truly ended.
        target = r + gamma * np.max(Q[s_next]) * (not terminated)
        Q[s, a] += alpha * (target - Q[s, a])
        s, done = s_next, terminated or truncated
```

A table has one entry for every state–action pair, which is impossible for large or continuous state spaces such as images or joint angles. The solution is a parameterized approximator $Q_\theta(s, a)$, usually a neural network.

## A Map of Deep RL Algorithms

```mermaid
flowchart TD
    RL["RL algorithms"] --> MF["Model-free"]
    RL --> MB["Model-based"]
    MF --> VB["Value-based<br/>learn Q, act greedily"]
    MF --> PG["Policy-based<br/>optimize pi directly"]
    VB --> DQN["DQN, Double DQN,<br/>Rainbow"]
    PG --> REI["No critic:<br/>REINFORCE, RLOO, GRPO"]
    VB --> AC["Actor-critic<br/>(both)"]
    PG --> AC
    AC --> ON["On-policy:<br/>A2C, TRPO, PPO"]
    AC --> OFF["Off-policy:<br/>DDPG, TD3, SAC"]
    MB --> PLAN["Planning with known rules:<br/>MCTS, AlphaZero"]
    MB --> LM["Learned models:<br/>Dyna, MBPO, MuZero, Dreamer"]
```

**On-policy** methods (A2C, PPO) learn only from data collected by the current policy and throw it away after an update. They are simple and stable but use samples inefficiently. **Off-policy** methods (DQN, SAC) learn from a replay buffer of older experience. They reuse data more but are harder to stabilize.

## Deep Q-Networks

The **Deep Q-Network** (Mnih et al., *Nature*, 2015) started the deep RL era. One architecture and one set of hyperparameters learned 49 Atari games from raw pixels, reaching human-level play on many of them. A convolutional network $Q_\theta$ is trained to minimize the squared TD error against a **target network** $Q_{\theta^-}$:

$$\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{B}}\!\left[\left( r + \gamma \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s, a) \right)^2 \right].$$

Combining bootstrapping, off-policy learning, and function approximation can make value estimates diverge. Sutton and Barto call this combination the **deadly triad**. DQN added two stabilizers that are now standard:

- **Experience replay.** Transitions are stored in a buffer $\mathcal{B}$ and sampled in random mini-batches. This breaks the correlation between consecutive samples and lets each transition be reused many times.
- **Target network.** The bootstrap target uses a copy $\theta^-$ of the weights that is updated only every few thousand steps, or slowly averaged by Polyak averaging, $\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-$. Otherwise the network would be chasing a target that moves with every update.

| Extension | Problem addressed | Idea |
|-----------|-------------------|------|
| **Double DQN** | The max operator overestimates values | The online network selects $a'$ and the target network evaluates it |
| **Dueling DQN** | Many states have similar value for every action | Separate streams for $V(s)$ and $A(s,a)$, combined as $Q = V + A - \operatorname{mean}_a A$ |
| **Prioritized replay** | Uniform sampling wastes updates | Sample transitions in proportion to their TD error |
| **$n$-step returns** | One-step targets propagate reward slowly | Bootstrap after $n$ real rewards |
| **Distributional RL (C51, QR-DQN)** | The mean hides risk and multimodality | Learn the full distribution of returns |
| **Noisy Nets** | $\varepsilon$-greedy explores poorly | Learned parametric noise in the weights |
| **Rainbow** (2017) | — | Combines all of the above |

Later Atari agents built on replay-based value learning: R2D2 added recurrence, and Agent57 (2020) was the first to beat the human baseline on all 57 games. DQN-style methods still need the $\max_{a'}$, which cannot be computed directly for continuous actions such as joint torques. That limitation motivates policy-gradient methods.

## Policy Gradient Methods

**Policy-gradient methods** parameterize the policy $\pi_\theta(a \mid s)$ directly, typically with a softmax output for discrete actions or a Gaussian for continuous ones, and do gradient ascent on $J(\theta) = \mathbb{E}_{\pi_\theta}[G_0]$. They handle continuous actions naturally and can represent stochastic policies, which are optimal in some partially observed and adversarial settings.

### The Policy Gradient Theorem and REINFORCE

The **policy gradient theorem** gives the gradient of expected return without requiring the transition dynamics:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, G_t \right].$$

The log-probability of each action is increased in proportion to the return that followed it, so actions from good trajectories become more likely and actions from bad ones less likely. The Monte Carlo estimate of this gradient is **REINFORCE** (Williams, 1992). It is unbiased but has high variance. Subtracting a state-dependent **baseline** $b(s_t)$ keeps the estimate unbiased, because $\mathbb{E}_{a \sim \pi}[\nabla_\theta \log \pi_\theta(a \mid s)\, b(s)] = 0$, and it can reduce variance a great deal:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\big(G_t - b(s_t)\big) \right].$$

The usual baseline is the learned state value $V(s_t)$, which leads to actor-critic methods.

### Actor-Critic and Advantage Estimation

In an **actor-critic** method, an **actor** $\pi_\theta$ chooses actions and a **critic** $V_\phi$ estimates their value. With the critic as the baseline, $G_t - V_\phi(s_t)$ estimates the advantage. The critic's one-step TD error is the lowest-variance (and most biased) estimate:

$$\hat{A}_t^{(1)} = \delta_t = r_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t).$$

**Generalized advantage estimation** (GAE; Schulman et al., 2015) takes an exponentially weighted sum of TD errors, and $\lambda$ trades bias against variance:

$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}.$$

$\lambda = 0$ gives the one-step TD error, and $\lambda = 1$ gives the Monte Carlo advantage. $\lambda \approx 0.95$ is the usual default. **A3C** (2016) ran many asynchronous actor-learners that updated shared weights. Its synchronous version **A2C** batches transitions from parallel environments and usually performs as well on GPUs.

### TRPO and PPO

A policy-gradient step that is too large can wreck performance, and the policy then collects bad data from which it may not recover. **TRPO** (2015) constrains each update to a KL-divergence trust region, which requires second-order optimization. **PPO** (Schulman et al., 2017) gets similar stability with a clipped first-order objective. With the probability ratio $\rho_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$:

$$\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\!\left[ \min\!\Big( \rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\big(\rho_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\big)\,\hat{A}_t \Big) \right].$$

Once the ratio for an advantageous action rises above $1 + \epsilon$ (typically $\epsilon = 0.2$), or the ratio for a disadvantageous one falls below $1 - \epsilon$, the objective stops rewarding further change. 

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="PPO clipped objective against the probability ratio, for a positive and a negative advantage">
  <text class="th" x="50" y="22">Action was better than expected (A &gt; 0)</text>
  <text class="t2" x="44" y="194" text-anchor="end">0</text>
  <rect class="box" x="137.0" y="40.0" width="116.0" height="175.0"/>
  <path class="axis" d="M50.0 190.0L340.0 190.0"/>
  <path class="edge dash" d="M50.0 142.5L340.0 47.5"/>
  <path class="s1" d="M50.0 142.5L52.9 141.6L55.8 140.6L58.7 139.7L61.6 138.7L64.5 137.8L67.4 136.8L70.3 135.8L73.2 134.9L76.1 133.9L79.0 133.0L81.9 132.1L84.8 131.1L87.7 130.2L90.6 129.2L93.5 128.2L96.4 127.3L99.3 126.3L102.2 125.4L105.1 124.5L108.0 123.5L110.9 122.5L113.8 121.6L116.7 120.7L119.6 119.7L122.5 118.8L125.4 117.8L128.3 116.8L131.2 115.9L134.1 115.0L137.0 114.0L139.9 113.0L142.8 112.1L145.7 111.1L148.6 110.2L151.5 109.2L154.4 108.3L157.3 107.3L160.2 106.4L163.1 105.5L166.0 104.5L168.9 103.5L171.8 102.6L174.7 101.7L177.6 100.7L180.5 99.8L183.4 98.8L186.3 97.9L189.2 96.9L192.1 96.0L195.0 95.0L197.9 94.0L200.8 93.1L203.7 92.1L206.6 91.2L209.5 90.2L212.4 89.3L215.3 88.3L218.2 87.4L221.1 86.5L224.0 85.5L226.9 84.6L229.8 83.6L232.7 82.7L235.6 81.7L238.5 80.8L241.4 79.8L244.3 78.9L247.2 77.9L250.1 77.0L253.0 76.0L255.9 76.0L258.8 76.0L261.7 76.0L264.6 76.0L267.5 76.0L270.4 76.0L273.3 76.0L276.2 76.0L279.1 76.0L282.0 76.0L284.9 76.0L287.8 76.0L290.7 76.0L293.6 76.0L296.5 76.0L299.4 76.0L302.3 76.0L305.2 76.0L308.1 76.0L311.0 76.0L313.9 76.0L316.8 76.0L319.7 76.0L322.6 76.0L325.5 76.0L328.4 76.0L331.3 76.0L334.2 76.0L337.1 76.0L340.0 76.0"/>
  <circle class="f1" cx="195.0" cy="95.0" r="4.5"/>
  <text class="t2" x="137" y="232" text-anchor="middle">0.8</text>
  <text class="t2" x="195" y="232" text-anchor="middle">1</text>
  <text class="t2" x="253" y="232" text-anchor="middle">1.2</text>
  <text class="t2" x="195" y="250" text-anchor="middle">probability ratio, new / old</text>
  <text class="t2" x="52" y="108">objective</text>
  <text class="t2" x="265" y="96">flat: no gain</text>
  <text class="t2" x="265" y="112">from going on</text>
  <text class="th" x="400" y="22">Action was worse than expected (A &lt; 0)</text>
  <text class="t2" x="394" y="74" text-anchor="end">0</text>
  <rect class="box" x="487.0" y="40.0" width="116.0" height="175.0"/>
  <path class="axis" d="M400.0 70.0L690.0 70.0"/>
  <path class="edge dash" d="M400.0 117.5L690.0 212.5"/>
  <path class="s2" d="M400.0 146.0L402.9 146.0L405.8 146.0L408.7 146.0L411.6 146.0L414.5 146.0L417.4 146.0L420.3 146.0L423.2 146.0L426.1 146.0L429.0 146.0L431.9 146.0L434.8 146.0L437.7 146.0L440.6 146.0L443.5 146.0L446.4 146.0L449.3 146.0L452.2 146.0L455.1 146.0L458.0 146.0L460.9 146.0L463.8 146.0L466.7 146.0L469.6 146.0L472.5 146.0L475.4 146.0L478.3 146.0L481.2 146.0L484.1 146.0L487.0 146.0L489.9 146.9L492.8 147.9L495.7 148.9L498.6 149.8L501.5 150.8L504.4 151.7L507.3 152.7L510.2 153.6L513.1 154.6L516.0 155.5L518.9 156.4L521.8 157.4L524.7 158.3L527.6 159.3L530.5 160.2L533.4 161.2L536.3 162.1L539.2 163.1L542.1 164.1L545.0 165.0L547.9 165.9L550.8 166.9L553.7 167.9L556.6 168.8L559.5 169.8L562.4 170.7L565.3 171.7L568.2 172.6L571.1 173.5L574.0 174.5L576.9 175.4L579.8 176.4L582.7 177.3L585.6 178.3L588.5 179.2L591.4 180.2L594.3 181.1L597.2 182.1L600.1 183.1L603.0 184.0L605.9 184.9L608.8 185.9L611.7 186.8L614.6 187.8L617.5 188.8L620.4 189.7L623.3 190.7L626.2 191.6L629.1 192.6L632.0 193.5L634.9 194.4L637.8 195.4L640.7 196.4L643.6 197.3L646.5 198.2L649.4 199.2L652.3 200.2L655.2 201.1L658.1 202.1L661.0 203.0L663.9 204.0L666.8 204.9L669.7 205.9L672.6 206.8L675.5 207.8L678.4 208.7L681.3 209.7L684.2 210.6L687.1 211.6L690.0 212.5"/>
  <circle class="f2" cx="545.0" cy="165.0" r="4.5"/>
  <text class="t2" x="487" y="232" text-anchor="middle">0.8</text>
  <text class="t2" x="545" y="232" text-anchor="middle">1</text>
  <text class="t2" x="603" y="232" text-anchor="middle">1.2</text>
  <text class="t2" x="545" y="250" text-anchor="middle">probability ratio, new / old</text>
  <text class="t2" x="404" y="166">flat: already</text>
  <text class="t2" x="404" y="182">pushed down</text>
</svg>
<figcaption>The clipped objective (solid) and the plain one (dashed) for ε = 0.2. Every update starts at the dot. A good action earns nothing more once its probability is 20% up, and a bad one once it is 20% down. On the other side the slope remains, so a move in the wrong direction can always be undone.</figcaption>
</figure>

Because of this, PPO can run several epochs of mini-batch updates on each batch of rollouts. The full loss adds a value-function regression term and an entropy bonus:

```python
import torch

def ppo_loss(logp_new, logp_old, adv, values, returns, entropy,
             clip_eps=0.2, vf_coef=0.5, ent_coef=0.01):
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)       # per-batch advantage normalization
    ratio = torch.exp(logp_new - logp_old)                # pi_new / pi_old
    policy_loss = -torch.min(ratio * adv,
                             torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv).mean()
    value_loss = (values - returns).pow(2).mean()
    return policy_loss + vf_coef * value_loss - ent_coef * entropy.mean()
```

PPO's results depend heavily on implementation details: advantage normalization, observation and reward normalization, orthogonal initialization, learning-rate annealing, and gradient clipping. Reference implementations such as CleanRL document these choices explicitly. PPO remains the default for on-policy control and was the original optimizer in RLHF. The clip is not a hard limit: it removes the incentive to go further but does not pull the policy back, so implementations also watch the KL divergence and stop early when it grows.

### Off-Policy Actor-Critic for Continuous Control

| Algorithm | Year | Policy | Key ideas |
|-----------|------|--------|-----------|
| **DDPG** | 2015 | Deterministic | Deterministic policy gradient through a learned $Q$; replay and target networks as in DQN |
| **TD3** | 2018 | Deterministic | Two critics with the minimum used as target (clipped double-Q), delayed actor updates, and target-policy smoothing to reduce overestimation |
| **SAC** | 2018 | Stochastic | Maximizes $\mathbb{E}\big[\sum_t r_t + \alpha\,\mathcal{H}(\pi(\cdot \mid s_t))\big]$, trading reward against policy entropy; temperature $\alpha$ tuned automatically |

SAC's entropy term keeps exploring without hand-tuned noise, and SAC is a strong default for continuous control from state vectors. Massively parallel on-policy PPO in GPU simulators is the other common recipe, especially for locomotion.

## Exploration

| Strategy | Mechanism | Typical use |
|----------|-----------|-------------|
| $\varepsilon$-greedy | Random action with probability $\varepsilon$, usually annealed | DQN family |
| Boltzmann / softmax | Sample $a \propto \exp(Q(s,a)/\tau)$ | Discrete actions |
| Gaussian or OU action noise | Add noise to a deterministic action | DDPG, TD3 |
| Entropy regularization | Bonus $\beta\,\mathcal{H}(\pi(\cdot \mid s))$ in the objective | A2C, PPO, SAC |
| Optimism / UCB | Bonus for rarely tried actions ("optimism in the face of uncertainty") | Bandits, MCTS (PUCT) |
| Thompson sampling | Act greedily on a sample from the posterior over values | Bandits, bootstrapped DQN |
| Intrinsic motivation | Bonus for novelty: count-based, curiosity from prediction error, or random network distillation (RND) | Sparse-reward games such as Montezuma's Revenge |

Undirected noise works when reward is dense. When reward is sparse and a random policy almost never reaches it, the agent needs **directed** exploration toward states it has not seen, from intrinsic bonuses or from a model.

## Model-Based Reinforcement Learning

**Model-based RL** learns a model $\hat{P}(s' \mid s, a)$, $\hat{R}(s, a)$ (or is given one) and uses it to plan or to generate simulated experience. It can need far fewer real interactions than model-free RL. The main risk is that the policy exploits errors in the model: plans that look good only because the model is wrong.

| Approach | How the model is used | Examples |
|----------|-----------------------|----------|
| Dyna-style | Imagined transitions supplement real ones in a model-free learner | Dyna-Q, MBPO |
| Receding-horizon planning | Plan a short trajectory at each step, execute the first action, then replan | MPC, PETS, TD-MPC2 |
| Tree search | Search over futures, balancing exploration with a UCB-style rule | MCTS in AlphaGo and AlphaZero |
| Value-equivalent models | Learn a latent model that predicts only reward, value, and policy, never raw observations | MuZero (2020) |
| World models / imagination | Learn latent dynamics and train the actor-critic entirely on imagined rollouts | Dreamer family |

**MuZero** matched AlphaZero at Go, chess, and shogi and set new results on Atari without being given the rules. **DreamerV3** (Hafner et al., published in *Nature* in 2025) used one set of hyperparameters across more than 150 tasks and was the first algorithm to collect diamonds in Minecraft from scratch, without human data or curricula. Large video-based "world models" trained on internet-scale data are now a separate research direction that uses these ideas for robotics and agents.

## Offline Reinforcement Learning

**Offline** (batch) RL learns a policy from a fixed dataset of logged interactions, with no further environment access. This matters where exploration is expensive or unsafe, as in healthcare, recommendation, and robotics from teleoperation logs. The main problem is **distribution shift**. For actions that do not appear in the data, $\max_{a'} Q(s', a')$ picks up overestimated values that the agent can never correct by trying them.

- **Policy constraints** keep the learned policy close to the behavior policy that collected the data (BCQ, TD3+BC).
- **Conservative value estimates** push down Q-values for out-of-distribution actions (CQL, 2020).
- **In-sample learning** avoids querying unseen actions at all, for example with expectile regression (IQL, 2021).
- **Sequence modeling** treats RL as conditional generation. The **Decision Transformer** (2021) predicts actions conditioned on a desired return-to-go.

Offline pretraining followed by online fine-tuning is common in robotics, and the constraint idea is closely related to the KL penalty used in RL for language models.

## Reinforcement Learning for Language Models

Since 2022 the most widely used application of RL has been post-training language models. The vocabulary carries over directly:

| RL term | In a language model |
|---------|---------------------|
| State | The prompt plus everything written so far |
| Action | The next token |
| Policy | The model |
| Episode | One response, or one agent run with its tool calls |
| Reward | Usually a single score at the end |
| Discount | Usually none: $\gamma = 1$ |

Two features make it unusual. The policy starts out good, because pretraining has already taught it to write, so exploration means sampling varied answers and not random babble. And the reward is attached to a whole response, so credit assignment among hundreds or thousands of tokens is crude.

[Post-Training and Reasoning](../../llm/post-training.html) covers the methods, results and failures in depth, and [Fine-Tuning](fine-tuning.html#llm-post-training) has the losses and code. The links back to this page are these.

### RLHF

**Reinforcement learning from human feedback** fits a reward model $r_\psi$ to human comparisons, then trains the policy against it with a penalty for leaving the reference model behind:

$$\max_\theta \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\Big[ r_\psi(x, y) \Big] - \beta\, \mathbb{E}_{x \sim \mathcal{D}}\Big[D_{\mathrm{KL}}\big( \pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x) \big)\Big].$$

The penalty plays the role that policy constraints play in offline RL, and for the same reason. The reward model, like a Q-function, is only trustworthy near the data it was trained on, and a strong optimizer will find the places where it is wrong. That is **reward hacking**: length, flattery or confident tone that scores well and helps nobody. DPO reaches the same optimum without a sampling loop; see [Fine-Tuning: DPO](fine-tuning.html#dpo-direct-preference-optimization).

### RL from Verifiable Rewards and GRPO

Where an answer can be checked by a program, such as a maths result or code with tests, the check replaces the reward model. This is how reasoning models are trained. DeepSeek-R1-Zero (2025) applied it directly to a base model, with no example reasoning, and self-checking and backtracking appeared because they raised the reward.

**GRPO** (Group Relative Policy Optimization, 2024) is PPO without the critic. For a language model the critic would be a second network of similar size. GRPO instead samples a group of $G$ responses to the same prompt and uses the group as its own baseline:

$$\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}.$$

This is the REINFORCE baseline from earlier, estimated by sampling. It works here because the same starting state, the prompt, can be replayed at will, which a robot cannot do. If every response scores the same, all advantages are zero, so prompts of intermediate difficulty teach the most.

Checkers can be gamed too, for instance by code that special-cases the tests. Whether this training creates new abilities or mainly makes existing ones reliable is [still debated](../../llm/post-training.html#what-rl-adds-and-what-it-does-not).

## Applications

```mermaid
timeline
    title Selected RL milestones
    1989 : Q-learning (Watkins)
    1992 : TD-Gammon reaches expert backgammon; REINFORCE
    2015 : DQN plays Atari from pixels (Nature)
    2016 : AlphaGo defeats Lee Sedol
    2017 : AlphaGo Zero and AlphaZero learn from self-play only; PPO
    2019 : AlphaStar (StarCraft II), OpenAI Five (Dota 2), robot-hand Rubik's cube
    2020 : MuZero; Agent57 beats human baseline on all 57 Atari games
    2022 : InstructGPT and ChatGPT popularize RLHF
    2024 : OpenAI o1 reasoning model; GRPO introduced
    2025 : DeepSeek-R1 (pure-RL reasoning); DreamerV3 in Nature; Sutton and Barto receive Turing Award
```

### Games

Games give clear rewards, unlimited simulated data, and human experts to compare against. **AlphaGo** (2016) combined supervised learning from human games, self-play policy gradients, and MCTS to beat Lee Sedol. **AlphaGo Zero** learned from self-play alone, and **AlphaZero** used the same algorithm for chess and shogi. **OpenAI Five** (Dota 2) and **AlphaStar** (StarCraft II) scaled self-play to long-horizon, partially observed, multi-agent games. AlphaStar used a league of agents that trained against each other to avoid strategy cycles. Techniques for imperfect-information games (counterfactual regret minimization plus search) produced superhuman poker agents such as Libratus and Pluribus.

### Robotics and Control

RL handles high-dimensional continuous control where hand-designed controllers struggle, including dexterous manipulation, legged locomotion, and drone racing. The central difficulty is the **sim-to-real gap**. **Domain randomization** varies physics, visuals, and sensor noise in simulation so that the real world looks like one more variation. Combined with GPU-parallel simulators that run thousands of environments at once, it is the standard recipe for quadruped and humanoid locomotion. Imitation learning and offline RL from teleoperation data increasingly complement it.

### Science and Systems

RL has also been used to discover algorithms and to control physical and computational systems. Examples include AlphaTensor (faster matrix-multiplication algorithms, 2022), AlphaDev (sorting routines merged into LLVM's libc++, 2023), tokamak plasma magnetic control (2022), and data-center cooling. **Contextual bandits**, the one-step special case of RL, are widely deployed in recommendation, advertising, and A/B testing.

## Practice and Tooling

| Tool | Role |
|------|------|
| [Gymnasium](https://gymnasium.farama.org/) | Standard environment API (`reset`, `step` returning `terminated` and `truncated`); maintained by the Farama Foundation |
| Stable-Baselines3 | Reliable PyTorch implementations of PPO, SAC, TD3, DQN, and others |
| CleanRL | Single-file reference implementations, useful for research and for learning implementation details |
| RLlib (Ray) | Distributed, multi-agent RL at cluster scale |
| MuJoCo, Isaac Lab, MJX / Brax | Physics simulators, including GPU-accelerated ones for massively parallel training |
| PettingZoo | Multi-agent environment API |
| TRL, verl, OpenRLHF | RL post-training for language models (PPO, GRPO, DPO) |

Deep RL results are notoriously variable. They can depend strongly on random seeds, implementation details, and reward scaling. Standard practice is to report results over multiple seeds (often 5–10) with confidence intervals or interquartile means rather than single best runs, to tune baselines as carefully as the proposed method, and to check reward functions for unintended shortcuts before long training runs.

## See also

- [ML Foundations](ml-foundations.html): optimization and generalization, used throughout RL.
- [Post-Training and Reasoning](../../llm/post-training.html): RL applied to language models, including reward hacking.
- [Fine-Tuning](fine-tuning.html): SFT, DPO and GRPO losses with training code.
- [Game AI](../../ai-ml/game-ai.html): search, planning and learning agents in games.
- [Frontier Research and Ethics](frontier-and-ethics.html): what optimizing the wrong objective means for safety.
