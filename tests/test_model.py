import torch
from model import BabyAIPolicy
from env_utils import make_env, obs_to_tensor

env = make_env(seed=42)
obs, _ = env.reset()

model = BabyAIPolicy()

image, direction, mission = obs_to_tensor(obs)

image_t     = torch.tensor(image).unsqueeze(0)      # (1, 7, 7, 3)
direction_t = torch.tensor(direction).unsqueeze(0)  # (1, 1)
missions    = [mission]

logits, value = model(image_t, direction_t, missions)

print("logits shape:", logits.shape)   # 应该是 (1, 7)
print("value shape:", value.shape)     # 应该是 (1, 1)
print("logits:", logits.detach())
print("value:", value.detach())
print("网络正常")