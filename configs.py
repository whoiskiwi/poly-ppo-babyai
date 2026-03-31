import gymnasium as gym
import minigrid
import pickle

def generate_configs(n=50, seed_start=0):
    configs = []
    for i in range(n):
        env = gym.make("BabyAI-PickupLoc-v0")
        obs, _ = env.reset(seed=seed_start + i)
        configs.append({
            "seed": seed_start + i,
            "mission": obs["mission"],
        })
        env.close()
    with open("configs.pkl", "wb") as f:
        pickle.dump(configs, f)
    print(f"已生成 {n} 个固定配置")
    for i, c in enumerate(configs[:3]):
        print(f"  config {i}: seed={c['seed']}, mission={c['mission']}")

if __name__ == "__main__":
    generate_configs(n=50)