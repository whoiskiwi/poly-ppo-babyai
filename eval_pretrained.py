import torch
import numpy as np
import gymnasium as gym
import minigrid
from model import BabyAIPolicy
from env_utils import obs_to_tensor, compute_reward

def evaluate(model, num_episodes=100, max_steps=100, seed_offset=0):
    device = torch.device("cpu")
    model.eval()

    successes = 0
    total_rewards = []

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
            reward = compute_reward(reward, step)
            total_reward += reward

            if terminated or truncated:
                break

        if total_reward > 0:
            successes += 1
        total_rewards.append(total_reward)
        env.close()

    success_rate = successes / num_episodes * 100
    avg_reward   = np.mean(total_rewards)
    print(f"episodes: {num_episodes} | success rate: {success_rate:.1f}% | avg reward: {avg_reward:.3f}")
    return success_rate, avg_reward

if __name__ == "__main__":
    device = torch.device("cpu")
    model  = BabyAIPolicy().to(device)
    model.load_state_dict(torch.load("checkpoints/ppo_rlft.pt", map_location=device, weights_only=False))
    print("Evaluating model:")
    evaluate(model, num_episodes=100)
