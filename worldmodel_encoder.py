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

model = LatentWorldModel()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

img = torch.randn(8, 3, 64, 64)
next_img = torch.randn(8, 3, 64, 64)
action = torch.randn(8, 2)
real_r = torch.randn(8, 1)

z = model.encoder(img)

with torch.no_grad():
    real_next_z = model.encoder(next_img)


pred_next_z, pred_r = model.step_dream(z, action)

loss = loss_fn(pred_next_z, real_next_z) + loss_fn(pred_r, real_r)
optimizer.zero_grad()
loss.backward()
optimizer.step()


with torch.no_grad():
    dream_z = model.encoder(img[:1])
    for _ in range(15):
        rand_act = torch.randn(1, 2)
        dream_z, r = model.step_dream(dream_z, rand_act)

print(f"Training Loss: {loss.item():.4f} | Final Dream State Shape: {dream_z.shape}")