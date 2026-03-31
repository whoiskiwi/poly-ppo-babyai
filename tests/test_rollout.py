from env_utils import make_env, obs_to_tensor, compute_reward

env = make_env(seed=42)
obs, info = env.reset()
total_reward = 0

for step in range(100):
    image, direction, mission = obs_to_tensor(obs)
    action = env.action_space.sample()  # 随机动作
    obs, reward, terminated, truncated, info = env.step(action)
    reward = compute_reward(reward, step)
    total_reward += reward
    if terminated or truncated:
        print(f"Episode 结束，步数: {step+1}，总奖励: {total_reward:.3f}")
        break
else:
    print(f"Episode 超时，总奖励: {total_reward:.3f}")