import torch
import torch.nn as nn
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
import minigrid
from model import BabyAIPolicy
from env_utils import obs_to_tensor, compute_reward

def collect_episode(env, model, device, max_steps=100):
    obs, _ = env.reset()
    log_probs = []
    rewards   = []

    for step in range(max_steps):
        image, direction, mission = obs_to_tensor(obs)
        image_t     = torch.tensor(image).unsqueeze(0).to(device)
        direction_t = torch.tensor(direction).unsqueeze(0).to(device)

        logits, _ = model(image_t, direction_t, [mission])
        dist      = Categorical(logits=logits)
        action    = dist.sample()
        log_p     = dist.log_prob(action)

        obs, reward, terminated, truncated, _ = env.step(action.item())
        reward = compute_reward(reward, step)

        log_probs.append(log_p.squeeze())
        rewards.append(reward)

        if terminated or truncated:
            break

    return log_probs, rewards

def compute_returns(rewards, gamma=1.0):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return torch.tensor(returns, dtype=torch.float32)

def evaluate(model, num_episodes=100, max_steps=100):
    device = torch.device("cpu")
    model.eval()
    successes = 0
    total_rewards = []

    for ep in range(num_episodes):
        env = gym.make("BabyAI-PickupLoc-v0")
        obs, _ = env.reset(seed=1000 + ep)  # fixed eval seeds, no overlap with training
        total_reward = 0

        for step in range(max_steps):
            image, direction, mission = obs_to_tensor(obs)
            image_t     = torch.tensor(image).unsqueeze(0).to(device)
            direction_t = torch.tensor(direction).unsqueeze(0).to(device)

            with torch.no_grad():
                logits, _ = model(image_t, direction_t, [mission])
            action = logits.argmax(dim=1).item()
            obs, reward, terminated, truncated, _ = env.step(action)
            reward = compute_reward(reward, step)
            total_reward += reward

            if terminated or truncated:
                break

        if total_reward > 0:
            successes += 1
        total_rewards.append(total_reward)
        env.close()

    model.train()
    success_rate = successes / num_episodes * 100
    avg_reward   = np.mean(total_rewards)
    return success_rate, avg_reward

def train_reinforce(num_iterations=1000):
    device = torch.device("cpu")
    env    = gym.make("BabyAI-PickupLoc-v0")
    model  = BabyAIPolicy().to(device)

    # Initialize from pretrained model
    model.load_state_dict(torch.load("checkpoints/pretrained.pt", map_location=device, weights_only=False))
    print("Starting RLFT from pretrained model")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    for iteration in range(num_iterations):
        log_probs, rewards = collect_episode(env, model, device)

        returns    = compute_returns(rewards).to(device)
        baseline   = returns.mean()
        advantages = returns - baseline
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        log_probs_t = torch.stack(log_probs)
        loss        = -(log_probs_t * advantages).mean()

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        if (iteration + 1) % 100 == 0:
            success_rate, avg_reward = evaluate(model, num_episodes=100)
            print(f"Iter {iteration+1:5d} | success: {success_rate:.1f}% | reward: {avg_reward:.3f}")

    torch.save(model.state_dict(), "checkpoints/reinforce_rlft.pt")
    print("REINFORCE RLFT done. Model saved to checkpoints/reinforce_rlft.pt")
    return model

if __name__ == "__main__":
    train_reinforce(num_iterations=1000)
