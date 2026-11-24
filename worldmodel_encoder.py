import torch
import torch.nn as nn
import torch.optim as optim

class LatentWorldModel(nn.Module):
    def __init__(self, latent_dim=32, action_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, latent_dim) 
        )

        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 64), nn.ReLU(),
            nn.Linear(64, latent_dim)
        )

        self.reward_head = nn.Linear(latent_dim, 1)

    def step_dream(self, z, action):
        delta_z = self.dynamics(torch.cat([z, action], dim=1))
        next_z = z + delta_z
        pred_r = self.reward_head(next_z)
        return next_z, pred_r