import torch
import torch.nn as nn
import numpy as np

def layer_init(layer, std=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0)
    return layer

class BabyAIPolicy(nn.Module):
    def __init__(self, action_dim=7, hidden_dim=128, vocab_size=100):
        super().__init__()

        # CNN: process 7x7x3 image
        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(3, 16, kernel_size=2)),   # -> 16x6x6
            nn.ReLU(),
            layer_init(nn.Conv2d(16, 32, kernel_size=2)),  # -> 32x5x5
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=2)),  # -> 64x4x4
            nn.ReLU(),
            nn.Flatten(),                                   # -> 1024
        )

        # GRU: encode mission text (word-level)
        self.word_embed = nn.Embedding(vocab_size, 32)
        self.gru = nn.GRU(32, 128, batch_first=True)

        # FC after concatenating CNN + GRU + direction
        # 1024 (CNN) + 128 (GRU) + 1 (direction) = 1153
        self.fc = layer_init(nn.Linear(1153, hidden_dim))

        # Actor head (outputs action logits)
        self.actor = layer_init(nn.Linear(hidden_dim, action_dim), std=0.01)

        # Critic head (outputs state value)
        self.critic = layer_init(nn.Linear(hidden_dim, 1), std=1.0)

        # Vocabulary: maps words to integers
        self.vocab = {}
        self.vocab_counter = 1  # 0 reserved for padding

    def tokenize(self, mission):
        """Convert mission string to list of integers."""
        tokens = []
        for word in mission.lower().split():
            if word not in self.vocab:
                self.vocab[word] = self.vocab_counter
                self.vocab_counter = min(self.vocab_counter + 1, 99)
            tokens.append(self.vocab[word])
        return tokens

    def encode_mission(self, missions, device):
        """Encode a batch of mission strings into vectors."""
        token_lists = [self.tokenize(m) for m in missions]
        max_len = max(len(t) for t in token_lists)
        padded = [t + [0] * (max_len - len(t)) for t in token_lists]
        tokens = torch.tensor(padded, dtype=torch.long, device=device)
        embedded = self.word_embed(tokens)          # (B, T, 32)
        _, hidden = self.gru(embedded)              # hidden: (1, B, 128)
        return hidden.squeeze(0)                    # (B, 128)

    def forward(self, image, direction, missions):
        """
        image:     (B, 7, 7, 3) float tensor
        direction: (B, 1) float tensor
        missions:  list of B strings
        """
        device = image.device

        # CNN expects (B, C, H, W) format
        x = image.permute(0, 3, 1, 2)   # -> (B, 3, 7, 7)
        img_feat = self.cnn(x)           # -> (B, 1024)

        # GRU encodes mission text
        mis_feat = self.encode_mission(missions, device)  # -> (B, 128)

        # Concatenate all features
        feat = torch.cat([img_feat, mis_feat, direction], dim=1)  # -> (B, 1153)
        feat = torch.relu(self.fc(feat))                          # -> (B, 128)

        logits = self.actor(feat)    # -> (B, 7)
        value  = self.critic(feat)   # -> (B, 1)
        return logits, value
