import gymnasium as gym
import minigrid
import numpy as np

env = gym.make("BabyAI-PickupLoc-v0")

# 第一次跑，记录动作
obs, _ = env.reset(seed=42)
actions = []
for _ in range(10):
    action = env.action_space.sample()
    actions.append(action)
    obs, reward, terminated, truncated, _ = env.step(action)
    if terminated or truncated:
        break

obs1 = obs.copy() if hasattr(obs, 'copy') else {k: v.copy() for k, v in obs.items()}
print("第一次跑，第10步图像 hash:", hash(obs1["image"].tobytes()))

# 重置到同一个 seed，重放动作
obs, _ = env.reset(seed=42)
for a in actions:
    obs, reward, terminated, truncated, _ = env.step(a)
    if terminated or truncated:
        break

obs2 = obs
print("重放后，第10步图像 hash:", hash(obs2["image"].tobytes()))
print("两次结果一致:", np.array_equal(obs1["image"], obs2["image"]))