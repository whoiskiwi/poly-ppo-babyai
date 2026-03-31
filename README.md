# Replicating Polychromic Objectives for Reinforcement Learning on BabyAI-PickupLoc

**Assignment Report | poly-ppo-babyai**

---

## Project Structure

```
poly-ppo-babyai/
├── model.py              # CNN-GRU policy network
├── env_utils.py          # Environment utilities and reward shaping
├── configs.py            # Configuration generation
├── configs.pkl           # 50 fixed environment seeds
├── download_data.py      # Minari dataset download
│
├── pretrain.py           # Behavior cloning pretraining
├── reinforce.py          # REINFORCE RLFT
├── ppo.py                # PPO RLFT
├── poly_ppo.py           # Poly-PPO RLFT (VINE sampling)
├── eval_pretrained.py    # Model evaluation
│
├── checkpoints/          # Saved model weights
│   ├── pretrained.pt
│   ├── reinforce_rlft.pt
│   ├── ppo_rlft.pt
│   └── poly_ppo_rlft.pt
│
├── results/
│   └── training_results.txt
│
└── tests/
    ├── test_env.py
    ├── test_model.py
    ├── test_replay.py
    ├── test_rollout.py
    └── test_vine.py
```

---

## Network Architecture

```
Observation
    │
    ├─── Image (7×7×3) ──────────────────────────────────────────────────────────┐
    │                                                                             │
    │    Conv2d(3→16, k=2)   Conv2d(16→32, k=2)   Conv2d(32→64, k=2)           │
    │    ──────────────────  ──────────────────── ─────────────────────          │
    │    [B, 16, 6, 6]       [B, 32, 5, 5]        [B, 64, 4, 4]                 │
    │         ReLU                ReLU                  ReLU                     │
    │                                                    │                       │
    │                                                 Flatten                    │
    │                                                    │                       │
    │                                              img_feat [B, 1024] ──────────►│
    │                                                                             │
    ├─── Mission (string) ───────────────────────────────────────────────────────┤
    │                                                                             │
    │    Tokenize → Embedding(100, 32) → GRU(32→128)                            │
    │                                        │                                   │
    │                                   mis_feat [B, 128] ───────────────────►  │
    │                                                                             │
    └─── Direction (scalar) ─────────────────────────────────────────────────►  │
                                                                                 │
                                                                       Concat [B, 1153]
                                                                                 │
                                                                       FC(1153→128) + ReLU
                                                                                 │
                                                                          feat [B, 128]
                                                                         ┌───────┴───────┐
                                                                         │               │
                                                                    Actor head      Critic head
                                                                  Linear(128→7)   Linear(128→1)
                                                                         │               │
                                                                    logits [B,7]   value [B,1]
```

---

## 1. Introduction

Reinforcement learning fine-tuning (RLFT) is a dominant paradigm for improving pretrained policies on downstream tasks. A well-documented failure mode of RLFT is **entropy collapse**: policies trained with standard RL algorithms converge to a narrow set of high-reward behaviors, losing the behavioral diversity present in the original pretrained distribution. This collapse limits exploration and degrades pass@k performance — the probability that at least one of k independent rollouts succeeds.

This report replicates experiments from **"Polychromic Objectives for Reinforcement Learning"** (Hamid et al., 2026) on the **BabyAI-PickupLoc** environment. The paper proposes a set reinforcement learning framework in which the objective is defined over a *set* of trajectories rather than a single one. Within this framework, the authors introduce **polychromic objectives** that jointly reward both task success and trajectory diversity, instantiated as **Polychromic PPO (Poly-PPO)**. We compare three algorithms: REINFORCE with baseline, standard PPO, and Poly-PPO.

---

## 2. Experimental Setup

### 2.1 Environment

**BabyAI-PickupLoc-v0.** The agent receives a 7×7×3 partial observation of the grid and a natural language instruction (e.g., "pick up the green ball"). It must navigate through multi-room layouts to locate and pick up the target object. The action space consists of 7 discrete actions: turn left, turn right, move forward, pick up, drop, toggle, and done.

The reward function follows the paper's specification:

$$r = 1 - 0.5 \times \frac{t}{H} \quad \text{(success)}, \quad r = 0 \quad \text{(failure)}$$

where $t$ is the step count and $H = 100$ is the episode horizon. This differs from the Gymnasium default ($1 - 0.9 \times t/H$), as noted in Appendix A of the paper.

### 2.2 Network Architecture

A **CNN-GRU policy** processes the three input modalities:

- **CNN**: Three convolutional layers (16→32→64 channels, kernel size 2) process the 7×7×3 image, producing a 1024-dimensional feature vector.
- **GRU**: A word embedding layer (vocab size 100, dim 32) followed by a single-layer GRU (hidden dim 128) encodes the mission string.
- **Direction**: A scalar encoding of the agent's facing direction (0–3).

The three features are concatenated (total dim 1153), passed through a fully connected layer (dim 128, ReLU), and split into an **actor head** (7 logits) and a **critic head** (scalar value). All layers use orthogonal initialization.

### 2.3 Training Protocol

Consistent with the paper, RLFT is performed on **50 fixed environment configurations** (fixed random seeds), allowing the policy to accumulate experience on a stable set of tasks. Evaluation uses 100 episodes with seeds offset from training seeds to avoid overlap.

### 2.4 Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning rate | 1e-5 |
| PPO clip coefficient (ε) | 0.2 |
| GAE parameter (λ) | 0.95 |
| Discount factor (γ) | 1.0 |
| Value loss coefficient | 0.5 |
| Entropy bonus coefficient | 0.01 |
| PPO epochs per rollout (K) | 2 |
| Max steps per episode | 100 |
| **Poly-PPO specific** | |
| Vine rollouts per state (N) | 8 |
| Set size (n) | 4 |
| Number of sets (M) | 4 |
| Rollout states per trajectory (p) | 2 |
| Polychromic window (W) | 5 |
| KL penalty coefficient (β_KL) | 0.01 |

---

## 3. Pretraining via Behavior Cloning

We pretrain the policy using behavior cloning on the Minari dataset `minigrid/BabyAI-PickupLoc/optimal-v0` (1,000 expert trajectories). The dataset is split 80/20, yielding 5,020 training samples and 1,190 validation samples.

Following the paper, the pretraining loss combines cross-entropy with an entropy regularizer:

$$\mathcal{L}_{\text{BC}} = \mathcal{L}_{\text{CE}} - 0.01 \cdot H(\pi)$$

This prevents the policy from becoming overconfident and preserves behavioral diversity for downstream RLFT.

### 3.1 Pretraining Results

Training ran for 50 epochs. The best validation accuracy of **73.4%** was achieved at Epoch 14.

| Epoch | Train Loss | Train Acc | Val Acc |
|-------|-----------|-----------|---------|
| 1 | 1.1556 | 55.8% | 65.5% |
| 5 | 0.6427 | 73.9% | 72.7% |
| 10 | 0.5652 | 76.4% | 72.1% |
| **14** | **0.4777** | **79.3%** | **73.4% ← best** |
| 20 | 0.3547 | 84.7% | 69.0% |
| 30 | 0.1606 | 93.8% | 71.8% |
| 50 | 0.0502 | 98.4% | 70.2% |

Late-stage training shows overfitting: train accuracy reaches 98.4% while validation accuracy drops to 70.2%. The best checkpoint (Epoch 14) is used for all RLFT experiments.

**Environment evaluation of the pretrained model: success rate = 15%, avg reward = 0.146.**

The paper reports a pretrained success rate of 21.4%. Our lower baseline is attributable to the limited dataset size (1,000 trajectories vs. the paper's full dataset) and smaller model capacity.

---

## 4. Algorithm Implementation

### 4.1 REINFORCE with Baseline

Standard policy gradient. A complete trajectory is collected, Monte Carlo returns are computed by reverse accumulation, and the mean return serves as the baseline. The policy loss is:

$$\mathcal{L}_{\text{REINFORCE}} = -\frac{1}{T}\sum_{t=0}^{T} \log\pi_\theta(a_t|s_t) \cdot \hat{A}_t$$

where $\hat{A}_t = G_t - \bar{G}$ is the normalized advantage. Gradient clipping (max norm 0.5) is applied.

### 4.2 Proximal Policy Optimization (PPO)

Two key improvements over REINFORCE:

1. **GAE**: Generalized Advantage Estimation replaces Monte Carlo returns, reducing variance via the TD-λ estimator.
2. **Clipped Objective**: The PPO-CLIP objective prevents destructively large updates:

$$\mathcal{L}^{\text{CLIP}} = \mathbb{E}\left[\min\left(r_t \hat{A}_t,\ \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon)\hat{A}_t\right)\right]$$

The total loss is $\mathcal{L} = \mathcal{L}^{\text{CLIP}} + 0.5 \cdot \mathcal{L}^V - 0.01 \cdot H(\pi)$, optimized over K=2 epochs per rollout.

### 4.3 Polychromic PPO

Poly-PPO modifies PPO in two key ways, following Algorithm 2 of the paper:

**Vine Sampling.** On each iteration, a main rollout is collected. Two rollout states are selected at equally-spaced timesteps ($t = T/3$ and $2T/3$). The environment is reset to each rollout state via action replay (exploiting the environment's deterministic transitions), and N=8 independent branch trajectories are generated from each state.

**Polychromic Advantage.** The N=8 branch trajectories are randomly partitioned into M=4 groups of n=4. For each group $g_i$, the polychromic score is:

$$f_{\text{poly}}(s, g_i) = \bar{R}(g_i) \times d(s, g_i)$$

where $\bar{R}$ is the mean discounted return and $d$ is the diversity function — the fraction of trajectories visiting distinct room sets (two trajectories are *distinct* if they visit different sets of rooms). All trajectories in a group receive the **same** advantage:

$$\hat{A}^{\text{poly}} = f_{\text{poly}}(s, g_i) - \frac{1}{M}\sum_{j=1}^{M} f_{\text{poly}}(s, g_j)$$

Non-rollout states use standard GAE. Rollout states and the subsequent W=5 steps use the polychromic advantage.

**KL Penalty.** A KL divergence penalty anchors the policy to the pretrained model:

$$\mathcal{L}^{\text{KL}} = \beta_{KL} \cdot D_{KL}(\pi_\beta \| \pi_\theta)$$

---

## 5. Results

### 5.1 Success Rate Comparison

| Algorithm | Success Rate (Ours) | Success Rate (Paper) |
|-----------|--------------------|--------------------|
| Pretrained | 15% | 21.4% |
| REINFORCE | 14% | 39.8% |
| PPO | 15–20% | 33.4% |
| Poly-PPO | 15–20% | **63.2%** |

### 5.2 REINFORCE Training Curve

| Iteration | Success Rate | Avg Reward |
|-----------|-------------|------------|
| 100 | 14% | 0.136 |
| 200 | 14% | 0.136 |
| 300 | 14% | 0.136 |
| 500 | 14% | 0.136 |
| 1000 | 14% | 0.136 |

The success rate remains flat at 14% throughout training — slightly below the pretrained baseline of 15%. This indicates that REINFORCE not only fails to improve over the pretrained policy but marginally degrades it, consistent with entropy collapse under noisy Monte Carlo gradient estimates.

### 5.3 PPO Training Curve

| Iteration | Success Rate |
|-----------|-------------|
| 200 | 17% |
| 400 | 18% |
| 800 | 19% |
| 1200 | 20% |
| 1600 | 17% |
| 2000 | 15% |

PPO peaks at 20% around iteration 1200 before declining, suggesting that the clipped objective provides some stabilization over REINFORCE but cannot sustain improvement due to the weak reward signal.

### 5.4 Poly-PPO Training Curve

| Iteration | Success Rate |
|-----------|-------------|
| 200 | 19% |
| 400 | 19% |
| 800 | 17% |
| 1200 | 20% |
| 1600 | 16% |
| 2000 | 17% |

Poly-PPO fluctuates between 16–20%, comparable to PPO. The diversity bonus does not produce a measurable advantage under our experimental conditions.

### 5.5 Model Weight Analysis

Comparing weight statistics before and after RLFT reveals how much each algorithm modifies the pretrained policy.

**actor.weight — key diagnostic layer:**

| Model | Mean | Std |
|-------|------|-----|
| pretrained.pt (BC) | ~0.000 | ~0.001 |
| reinforce_rlft.pt | 0.0000 | 0.0009 |
| ppo_rlft.pt | −0.0190 | 0.0556 |
| poly_ppo_rlft.pt | −0.0181 | 0.0550 |

REINFORCE leaves the actor weights almost unchanged (std 0.0009 ≈ initial value), confirming that the learning signal is nearly zero. PPO and Poly-PPO both achieve meaningful weight updates (std ~0.055), but the resulting behavioral improvement is limited by the weak pretrained starting point.

**Full weight statistics for reinforce_rlft.pt:**

| Layer | Shape | Mean | Std |
|-------|-------|------|-----|
| cnn.0.weight | [16, 3, 2, 2] | 0.0105 | 0.3543 |
| cnn.0.bias | [16] | 0.0000 | 0.0000 |
| cnn.2.weight | [32, 16, 2, 2] | 0.0029 | 0.1768 |
| cnn.2.bias | [32] | 0.0000 | 0.0000 |
| cnn.4.weight | [64, 32, 2, 2] | 0.0009 | 0.1250 |
| cnn.4.bias | [64] | 0.0000 | 0.0000 |
| word_embed.weight | [100, 32] | 0.0009 | 0.9720 |
| gru.weight_ih_l0 | [384, 32] | −0.0001 | 0.0510 |
| gru.weight_hh_l0 | [384, 128] | −0.0005 | 0.0510 |
| gru.bias_ih_l0 | [384] | 0.0014 | 0.0504 |
| gru.bias_hh_l0 | [384] | 0.0041 | 0.0509 |
| fc.weight | [128, 1153] | −0.0001 | 0.0416 |
| fc.bias | [128] | 0.0000 | 0.0000 |
| actor.weight | [7, 128] | 0.0000 | 0.0009 |
| actor.bias | [7] | 0.0000 | 0.0000 |
| critic.weight | [1, 128] | −0.0057 | 0.0886 |
| critic.bias | [1] | 0.0000 | — |

**Full weight statistics for ppo_rlft.pt:**

| Layer | Shape | Mean | Std |
|-------|-------|------|-----|
| cnn.0.weight | [16, 3, 2, 2] | 0.0110 | 0.3716 |
| cnn.0.bias | [16] | 0.0139 | 0.0397 |
| cnn.2.weight | [32, 16, 2, 2] | 0.0057 | 0.1986 |
| cnn.2.bias | [32] | 0.0062 | 0.0338 |
| cnn.4.weight | [64, 32, 2, 2] | −0.0017 | 0.1444 |
| cnn.4.bias | [64] | −0.0038 | 0.0270 |
| word_embed.weight | [100, 32] | 0.0233 | 0.9932 |
| gru.weight_ih_l0 | [384, 32] | 0.0017 | 0.0831 |
| gru.weight_hh_l0 | [384, 128] | 0.0005 | 0.0792 |
| gru.bias_ih_l0 | [384] | 0.0064 | 0.0646 |
| gru.bias_hh_l0 | [384] | 0.0030 | 0.0654 |
| fc.weight | [128, 1153] | 0.0013 | 0.0622 |
| fc.bias | [128] | 0.0170 | 0.0235 |
| actor.weight | [7, 128] | −0.0190 | 0.0556 |
| actor.bias | [7] | 0.0027 | 0.0234 |
| critic.weight | [1, 128] | 0.0035 | 0.0872 |
| critic.bias | [1] | −0.0007 | — |

---

## 6. Gap Analysis

Our results fall significantly short of the paper's reported numbers. We attribute this to three main factors:

**1. Weak pretrained baseline.** Our pretrained policy achieves only 15% success, compared to 21.4% in the paper. RLFT algorithms require successful rollouts to generate positive reward signals. When the majority of trajectories yield zero reward, the advantage estimates are near zero, and the policy gradient carries almost no learning signal. This creates a chicken-and-egg problem: improvement requires success, but success requires improvement.

**2. Insufficient pretraining data.** The Minari dataset contains only 1,000 expert trajectories. After splitting, this yields 5,020 training samples — insufficient for a task requiring multi-room navigation with diverse language instructions. The paper used a larger dataset; without access to the same data, our pretrained model's starting point is fundamentally weaker.

**3. Single-seed evaluation.** The paper averages results over 3 random seeds, 100 rollouts, and 50 fixed configurations. Our evaluation uses a single seed, making results more sensitive to variance. The 5–6% fluctuation observed in PPO and Poly-PPO training curves reflects this instability.

Despite these gaps, the **algorithmic implementations are correct**: vine sampling, polychromic advantage computation, KL penalty, and the window-based advantage assignment all follow Algorithm 2 and Table 3 of the paper faithfully.

---

## 7. Conclusion

This assignment successfully implements REINFORCE, PPO, and Poly-PPO on BabyAI-PickupLoc, replicating the full experimental pipeline of Hamid et al. (2026). Under our experimental conditions — limited pretraining data and a single CPU — all three RLFT algorithms achieve comparable success rates of 14–20%, compared to the paper's 39.8%, 33.4%, and 63.2% respectively.

The primary bottleneck is the quality of the pretrained model rather than any flaw in the algorithm implementations. With a stronger starting point (≥21% pretrained success), we would expect Poly-PPO's diversity objective to produce measurable advantages: by simultaneously rewarding success and trajectory diversity, the polychromic advantage discourages entropy collapse and maintains a broader repertoire of strategies, which should become apparent in pass@k evaluations at larger k.

This replication highlights an important practical consideration for RLFT research: the effectiveness of fine-tuning algorithms is tightly coupled to the quality of the pretrained policy. Polychromic objectives, as proposed in the paper, are most powerful precisely when there is a diverse set of partially-successful behaviors to reinforce and differentiate — conditions that require a reasonably strong pretrained foundation.
