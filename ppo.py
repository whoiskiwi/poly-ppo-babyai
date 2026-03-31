import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
import minigrid
import pickle
from torch.distributions import Categorical
from model import BabyAIPolicy
from env_utils import obs_to_tensor, compute_reward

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

def collect_rollout(env, model, device, seed, max_steps=100):
    # Reset with fixed seed to train on the same configuration
    obs, _ = env.reset(seed=seed)
    images, directions, missions = [], [], []
    actions, log_probs_old, values, rewards, dones = [], [], [], [], []

    for step in range(max_steps):
        image, direction, mission = obs_to_tensor(obs)
        image_t     = torch.tensor(image).unsqueeze(0).to(device)
        direction_t = torch.tensor(direction).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, value = model(image_t, direction_t, [mission])

        dist   = Categorical(logits=logits)
        action = dist.sample()
        log_p  = dist.log_prob(action)

        obs, reward, terminated, truncated, _ = env.step(action.item())
        reward = compute_reward(reward, step)
        done   = terminated or truncated

        images.append(image)
        directions.append(direction)
        missions.append(mission)
        actions.append(action.item())
        log_probs_old.append(log_p.item())
        values.append(value.item())
        rewards.append(reward)
        dones.append(done)

        if done:
            break

    return images, directions, missions, actions, log_probs_old, values, rewards, dones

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

def train_ppo(num_iterations=2000):
    device = torch.device("cpu")
    model  = BabyAIPolicy().to(device)
    model.load_state_dict(torch.load("checkpoints/pretrained.pt", map_location=device, weights_only=False))
    print("Starting PPO RLFT from pretrained model (50 fixed configs)")

    # Load fixed configs
    with open("configs.pkl", "rb") as f:
        configs = pickle.load(f)
    seeds = [c["seed"] for c in configs]  # 50 fixed seeds

    env       = gym.make("BabyAI-PickupLoc-v0")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    eps   = 0.2
    c_vf  = 0.5
    c_ent = 0.01
    K     = 2
    gamma = 1.0
    lam   = 0.95

    for iteration in range(num_iterations):
        # Cycle through 50 fixed configs
        seed = seeds[iteration % len(seeds)]

        images, directions, missions, actions, log_probs_old, values, rewards, dones = \
            collect_rollout(env, model, device, seed)

        advantages, returns = compute_gae(rewards, values, dones, gamma, lam)

        img_t = torch.tensor(np.array(images),     dtype=torch.float32).to(device)
        dir_t = torch.tensor(np.array(directions), dtype=torch.float32).to(device)
        act_t = torch.tensor(actions,              dtype=torch.long).to(device)
        lpo_t = torch.tensor(log_probs_old,        dtype=torch.float32).to(device)
        adv_t = torch.tensor(advantages,           dtype=torch.float32).to(device)
        ret_t = torch.tensor(returns,              dtype=torch.float32).to(device)

        if len(adv_t) > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        for _ in range(K):
            logits_new, values_new = model(img_t, dir_t, missions)
            dist_new      = Categorical(logits=logits_new)
            log_probs_new = dist_new.log_prob(act_t)
            entropy       = dist_new.entropy().mean()

            ratio    = torch.exp(log_probs_new - lpo_t)
            pg1      = ratio * adv_t
            pg2      = torch.clamp(ratio, 1 - eps, 1 + eps) * adv_t
            L_policy = -torch.min(pg1, pg2).mean()
            L_value  = ((values_new.squeeze() - ret_t) ** 2).mean()
            loss     = L_policy + c_vf * L_value - c_ent * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

        if (iteration + 1) % 200 == 0:
            print(f"Iter {iteration+1:5d}", end=" | ")
            evaluate(model, num_episodes=100)

    torch.save(model.state_dict(), "checkpoints/ppo_rlft.pt")
    print("PPO RLFT done. Model saved to checkpoints/ppo_rlft.pt")
    return model

if __name__ == "__main__":
    train_ppo(num_iterations=2000)
