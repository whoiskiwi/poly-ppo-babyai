import torch
import torch.nn as nn
import numpy as np
import minari
from torch.distributions import Categorical
from torch.utils.data import Dataset, DataLoader
from model import BabyAIPolicy

class BabyAIDataset(Dataset):
    def __init__(self, dataset, train=True, train_ratio=0.8):
        self.samples = []

        all_episodes = list(dataset.iterate_episodes())
        n = len(all_episodes)
        split = int(n * train_ratio)
        episodes = all_episodes[:split] if train else all_episodes[split:]

        for ep in episodes:
            images     = ep.observations["image"][:-1].astype(np.float32) / 10.0
            directions = ep.observations["direction"][:-1]
            missions   = ep.observations["mission"][:-1]
            actions    = ep.actions

            for t in range(len(actions)):
                self.samples.append({
                    "image":     images[t],
                    "direction": np.array([directions[t]], dtype=np.float32),
                    "mission":   missions[t],
                    "action":    int(actions[t]),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_fn(batch):
    images     = torch.tensor(np.stack([b["image"] for b in batch]))
    directions = torch.tensor(np.stack([b["direction"] for b in batch]))
    missions   = [b["mission"] for b in batch]
    actions    = torch.tensor([b["action"] for b in batch], dtype=torch.long)
    return images, directions, missions, actions

def train_bc(num_epochs=50):
    device  = torch.device("cpu")
    dataset = minari.load_dataset("minigrid/BabyAI-PickupLoc/optimal-v0")

    train_set = BabyAIDataset(dataset, train=True)
    val_set   = BabyAIDataset(dataset, train=False)
    print(f"Train samples: {len(train_set)}, val samples: {len(val_set)}")

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True,  collate_fn=collate_fn)
    val_loader   = DataLoader(val_set,   batch_size=64, shuffle=False, collate_fn=collate_fn)

    model     = BabyAIPolicy().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0

        for images, directions, missions, actions in train_loader:
            images, directions, actions = images.to(device), directions.to(device), actions.to(device)
            logits, _ = model(images, directions, missions)

            # Cross-entropy loss + entropy regularization (as in paper)
            # Subtracting entropy encourages policy diversity and prevents overconfidence
            dist    = Categorical(logits=logits)
            entropy = dist.entropy().mean()
            loss    = criterion(logits, actions) - 0.01 * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            train_loss    += loss.item()
            train_correct += (logits.argmax(dim=1) == actions).sum().item()
            train_total   += len(actions)

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, directions, missions, actions in val_loader:
                images, directions, actions = images.to(device), directions.to(device), actions.to(device)
                logits, _ = model(images, directions, missions)
                val_correct += (logits.argmax(dim=1) == actions).sum().item()
                val_total   += len(actions)

        train_acc = train_correct / train_total
        val_acc   = val_correct / val_total
        avg_loss  = train_loss / len(train_loader)
        print(f"Epoch {epoch+1:3d} | loss: {avg_loss:.4f} | train acc: {train_acc:.3f} | val acc: {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "checkpoints/pretrained.pt")
            print(f"  -> Best model saved val_acc={val_acc:.3f}")

    print(f"\nPretraining done. Best val acc: {best_val_acc:.3f}")
    print("Model saved to checkpoints/pretrained.pt")

if __name__ == "__main__":
    train_bc(num_epochs=50)
