import minari

dataset = minari.load_dataset("minigrid/BabyAI-PickupLoc/optimal-v0")
print(f"共 {dataset.total_episodes} 条轨迹")

ep = next(iter(dataset.iterate_episodes()))
print("观察 keys:", ep.observations.keys())
print("图像 shape:", ep.observations["image"].shape)
print("动作 shape:", ep.actions.shape)
print("奖励 shape:", ep.rewards.shape)
print("任务示例:", ep.observations["mission"][0])
print("动作示例（前5步）:", ep.actions[:5])