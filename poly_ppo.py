import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
import minigrid
import pickle
from torch.distributions import Categorical
from model import BabyAIPolicy
from env_utils import obs_to_tensor, compute_reward

# ── Evaluation ────────────────────────────────────────────────
def evaluate(model, num_episodes=100, max_steps=100, seed_offset=1000):
    device = torch.device("cpu")
    model.eval()
    successes, total_rewards = 0, []
    for ep in range(num_episodes):
        env = gym.make("BabyAI-PickupLoc-v0")
        obs, _ = env.reset(seed=seed_offset + ep)
        total_reward = 0
        for step in range(max_steps):
            image, direction, mission = obs_to_tensor(obs)
            image_t     = torch.tensor(image).unsqueeze(0).to(device)
            direction_t = torch.tensor(direction).unsqueeze(0).to(device)
            with torch.no_grad():
                logits, _ = model(image_t, direction_t, [mission])
            action = logits.argmax(dim=1).item()
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += compute_reward(reward, step)
            if terminated or truncated:
                break
        if total_reward > 0:
            successes += 1
        total_rewards.append(total_reward)
        env.close()
    model.train()
    sr = successes / num_episodes * 100
    ar = np.mean(total_rewards)
    print(f"  success: {sr:.1f}% | avg reward: {ar:.3f}")
    return sr, ar

# ── Diversity ─────────────────────────────────────────────────
def compute_diversity(trajectories_rooms):
    """
    Compute diversity of a set of trajectories.
    trajectories_rooms: list of sets, each set is the rooms visited by one trajectory.
    Returns: fraction of distinct trajectories (d=0 means all identical, d=1 means all distinct).

    Paper definition: two trajectories are distinct iff they visit different room sets.
    d = number of distinct trajectories / total trajectories.
    """
    n = len(trajectories_rooms)
    if n <= 1:
        return 0.0
    unique = set()
    for rooms in trajectories_rooms:
        unique.add(frozenset(rooms))
    if len(unique) == 1:
        return 0.0
    return len(unique) / n

def get_visited_rooms(env, obs_seq):
    """
    Infer visited rooms from a trajectory's observation sequence.
    Uses a coarse partition of agent positions to distinguish rooms.
    Simplified: uses image center pixel as a proxy for room identity.
    """
    rooms = set()
    for obs in obs_seq:
        img = obs["image"]
        center = tuple(img[3, 3, :].tolist())  # center cell of 7x7 image
        rooms.add(center)
    return rooms

# ── Main rollout (records actions for replay) ─────────────────
def collect_main_rollout(env, model, device, seed, max_steps=100):
    obs, _ = env.reset(seed=seed)
    images, directions, missions, actions = [], [], [], []
    obs_history = [obs]

    for step in range(max_steps):
        image, direction, mission = obs_to_tensor(obs)
        image_t     = torch.tensor(image).unsqueeze(0).to(device)
        direction_t = torch.tensor(direction).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, _ = model(image_t, direction_t, [mission])
        dist   = Categorical(logits=logits)
        action = dist.sample()

        obs, reward, terminated, truncated, _ = env.step(action.item())
        images.append(image)
        directions.append(direction)
        missions.append(mission)
        actions.append(action.item())
        obs_history.append(obs)

        if terminated or truncated:
            break

    return images, directions, missions, actions, obs_history

# ── VINE: generate N branch trajectories from a rollout state ─
def collect_vine_rollouts(env, model, device, seed,
                          prefix_actions, rollout_step,
                          N=8, max_steps=100):
    """
    Generate N branch trajectories from rollout_step.
    Uses replay: reset to seed, replay prefix_actions, then independently
    sample N trajectories from that state.
    Returns per-trajectory: (images, directions, missions, actions, rewards, dones, obs_history)
    """
    branch_trajectories = []

    for _ in range(N):
        # Reset and replay to rollout state
        obs, _ = env.reset(seed=seed)
        for a in prefix_actions[:rollout_step]:
            obs, _, terminated, truncated, _ = env.step(a)
            if terminated or truncated:
                break

        # Independently sample from rollout state
        imgs, dirs, miss, acts, rews, dns = [], [], [], [], [], []
        obs_hist = [obs]

        for step in range(max_steps - rollout_step):
            image, direction, mission = obs_to_tensor(obs)
            image_t     = torch.tensor(image).unsqueeze(0).to(device)
            direction_t = torch.tensor(direction).unsqueeze(0).to(device)

            with torch.no_grad():
                logits, _ = model(image_t, direction_t, [mission])
            dist   = Categorical(logits=logits)
            action = dist.sample()

            obs, reward, terminated, truncated, _ = env.step(action.item())
            reward = compute_reward(reward, step + rollout_step)
            done   = terminated or truncated

            imgs.append(image)
            dirs.append(direction)
            miss.append(mission)
            acts.append(action.item())
            rews.append(reward)
            dns.append(done)
            obs_hist.append(obs)

            if done:
                break

        branch_trajectories.append((imgs, dirs, miss, acts, rews, dns, obs_hist))

    return branch_trajectories

# ── Polychromic advantage ──────────────────────────────────────
def compute_polychromic_advantage(branch_trajectories, n=4, M=4):
    """
    Split N=8 trajectories into M=4 groups (n=4 each).
    For each group compute f_poly = mean(R) * d,
    then subtract the mean of M groups as baseline.

    Returns: per-trajectory polychromic advantage (scalar, shared across all steps in group).
    Paper: all timesteps within a group share the same advantage value.
    """
    N = len(branch_trajectories)
    indices = np.random.permutation(N)
    groups  = [indices[i*n:(i+1)*n] for i in range(M)]

    group_scores = []
    for group in groups:
        returns = []
        rooms_list = []
        for idx in group:
            imgs, dirs, miss, acts, rews, dns, obs_hist = branch_trajectories[idx]
            R = sum(rews)
            returns.append(R)
            rooms = get_visited_rooms(None, obs_hist)
            rooms_list.append(rooms)

        mean_R = np.mean(returns) if returns else 0.0
        d      = compute_diversity(rooms_list)
        f_poly = mean_R * d if not np.isnan(mean_R) else 0.0
        group_scores.append(f_poly)

    baseline = np.mean(group_scores)

    traj_advantages = {}
    for gi, group in enumerate(groups):
        adv = group_scores[gi] - baseline
        for idx in group:
            traj_advantages[idx] = adv

    return traj_advantages

# ── GAE ───────────────────────────────────────────────────────
def compute_gae(rewards, values, dones, gamma=1.0, lam=0.95):
    T = len(rewards)
    advantages = [0.0] * T
    gae = 0.0
    for t in reversed(range(T)):
        next_val         = values[t + 1] if t + 1 < T else 0.0
        next_nonterminal = 0.0 if dones[t] else 1.0
        delta            = rewards[t] + gamma * next_val * next_nonterminal - values[t]
        gae              = delta + gamma * lam * next_nonterminal * gae
        advantages[t]    = gae
    returns = [advantages[t] + values[t] for t in range(T)]
    return advantages, returns

# ── Poly-PPO main training loop ───────────────────────────────
def train_poly_ppo(num_iterations=2000):
    device = torch.device("cpu")
    model  = BabyAIPolicy().to(device)
    model.load_state_dict(torch.load("checkpoints/pretrained.pt", map_location=device,
                                      weights_only=False))
    # Save behavior policy (for KL penalty)
    model_beta = BabyAIPolicy().to(device)
    model_beta.load_state_dict(model.state_dict())
    model_beta.eval()
    print("Starting Poly-PPO RLFT from pretrained model")

    with open("configs.pkl", "rb") as f:
        configs = pickle.load(f)
    seeds = [c["seed"] for c in configs]

    env       = gym.make("BabyAI-PickupLoc-v0")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    # Hyperparameters (paper Table 3)
    eps     = 0.2
    c_vf    = 0.5
    c_ent   = 0.01
    beta_kl = 0.01   # KL penalty coefficient
    K       = 2
    gamma   = 1.0
    lam     = 0.95
    N       = 8       # vine trajectories per rollout state
    n       = 4       # trajectories per group
    M       = 4       # number of groups
    p       = 2       # number of rollout states
    W       = 5       # polychromic window size

    for iteration in range(num_iterations):
        seed = seeds[iteration % len(seeds)]

        # Phase 1: collect main rollout
        images, directions, missions, main_actions, obs_history = \
            collect_main_rollout(env, model, device, seed)

        T = len(main_actions)
        if T < p + 1:
            continue

        # Select p=2 rollout states (evenly spaced)
        rollout_steps = [T // (p + 1), 2 * T // (p + 1)]

        # Phase 2: compute GAE advantages for main rollout
        values = []
        with torch.no_grad():
            for i in range(T):
                img_t = torch.tensor(images[i]).unsqueeze(0).to(device)
                dir_t = torch.tensor(directions[i]).unsqueeze(0).to(device)
                _, v  = model(img_t, dir_t, [missions[i]])
                values.append(v.item())

        main_rewards = []
        env.reset(seed=seed)
        for a in main_actions:
            _, r, term, trunc, _ = env.step(a)
            main_rewards.append(compute_reward(r, len(main_rewards)))
            if term or trunc:
                break

        main_dones = [False] * len(main_rewards)
        if main_rewards:
            main_dones[-1] = True

        gae_advantages, gae_returns = compute_gae(
            main_rewards, values, main_dones, gamma, lam)

        # Phase 3: vine sampling at each rollout state
        all_vine_data   = []  # training data from all vine trajectories
        rollout_adv_map = {}  # polychromic advantages near rollout states

        for rs in rollout_steps:
            branches = collect_vine_rollouts(
                env, model, device, seed,
                main_actions, rs, N=N)

            traj_advantages = compute_polychromic_advantage(branches, n=n, M=M)

            for idx, (imgs, dirs, miss, acts, rews, dns, _) in enumerate(branches):
                poly_adv = traj_advantages[idx]
                for t in range(len(acts)):
                    all_vine_data.append({
                        "image":     imgs[t],
                        "direction": dirs[t],
                        "mission":   miss[t],
                        "action":    acts[t],
                        "advantage": poly_adv,  # shared within group
                        "ret":       sum(rews),
                    })

            # Override main rollout advantages near rollout states with polychromic advantage
            mean_poly_adv = np.mean(list(traj_advantages.values()))
            for w in range(W):
                if rs + w < T:
                    rollout_adv_map[rs + w] = mean_poly_adv

        # Phase 4: merge main rollout data (use polychromic adv near rollout states)
        main_data = []
        for t in range(len(main_actions)):
            adv = rollout_adv_map.get(t, gae_advantages[t])
            main_data.append({
                "image":     images[t],
                "direction": directions[t],
                "mission":   missions[t],
                "action":    main_actions[t],
                "advantage": adv,
                "ret":       gae_returns[t],
            })

        all_data = main_data + all_vine_data
        all_data = [d for d in all_data if not np.isnan(d["advantage"]) and not np.isnan(d["ret"])]
        if len(all_data) == 0:
            continue

        # Phase 5: PPO update
        imgs_t = torch.tensor(
            np.array([d["image"] for d in all_data]),
            dtype=torch.float32).to(device)
        dirs_t = torch.tensor(
            np.array([d["direction"] for d in all_data]),
            dtype=torch.float32).to(device)
        miss_t = [d["mission"] for d in all_data]
        acts_t = torch.tensor(
            [d["action"] for d in all_data],
            dtype=torch.long).to(device)
        advs_t = torch.tensor(
            [d["advantage"] for d in all_data],
            dtype=torch.float32).to(device)
        rets_t = torch.tensor(
            [d["ret"] for d in all_data],
            dtype=torch.float32).to(device)

        if len(advs_t) > 1:
            advs_t = (advs_t - advs_t.mean()) / (advs_t.std() + 1e-8)

        # Collect old log_probs for importance sampling
        with torch.no_grad():
            logits_old, _ = model(imgs_t, dirs_t, miss_t)
            lpo_t = Categorical(logits=logits_old).log_prob(acts_t)

        for _ in range(K):
            logits_new, values_new = model(imgs_t, dirs_t, miss_t)
            dist_new      = Categorical(logits=logits_new)
            log_probs_new = dist_new.log_prob(acts_t)
            entropy       = dist_new.entropy().mean()

            ratio    = torch.exp(log_probs_new - lpo_t)
            pg1      = ratio * advs_t
            pg2      = torch.clamp(ratio, 1 - eps, 1 + eps) * advs_t
            L_policy = -torch.min(pg1, pg2).mean()
            L_value  = ((values_new.squeeze() - rets_t) ** 2).mean()

            # KL penalty to stay close to pretrained model
            with torch.no_grad():
                logits_beta, _ = model_beta(imgs_t, dirs_t, miss_t)
            log_beta  = torch.log_softmax(logits_beta, dim=-1)
            log_theta = torch.log_softmax(logits_new, dim=-1)
            kl_loss   = (torch.exp(log_beta) * (log_beta - log_theta)).sum(-1).mean()

            loss = L_policy + c_vf * L_value - c_ent * entropy + beta_kl * kl_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

        if (iteration + 1) % 200 == 0:
            print(f"Iter {iteration+1:5d}", end=" | ")
            evaluate(model, num_episodes=100)

    torch.save(model.state_dict(), "checkpoints/poly_ppo_rlft.pt")
    print("Poly-PPO RLFT done. Model saved to checkpoints/poly_ppo_rlft.pt")
    return model

if __name__ == "__main__":
    train_poly_ppo(num_iterations=2000)
