import gymnasium as gym
import minigrid

env = gym.make("BabyAI-PickupLoc-v0")
obs, info = env.reset()

print("观察 keys:", obs.keys())
print("图像 shape:", obs["image"].shape)
print("任务:", obs["mission"])

obs, reward, terminated, truncated, info = env.step(0)
print("奖励:", reward)
print("环境正常")