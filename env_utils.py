import gymnasium as gym
import minigrid
import numpy as np

def make_env(seed=None):
    env = gym.make("BabyAI-PickupLoc-v0")
    if seed is not None:
        env.reset(seed=seed)
    return env

def obs_to_tensor(obs):
    """Convert environment observation to neural network input."""
    image = obs["image"].astype(np.float32) / 10.0  # normalize to ~0-1
    direction = np.array([obs["direction"]], dtype=np.float32)
    return image, direction, obs["mission"]

def compute_reward(reward, step, max_steps=100):
    """
    Reward shaping from the paper: 1 - 0.5 * (t/H)
    Overrides gymnasium default of 1 - 0.9 * (t/H)
    """
    if reward > 0:
        return 1.0 - 0.5 * (step / max_steps)
    return 0.0
