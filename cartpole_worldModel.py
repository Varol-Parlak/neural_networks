import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

env = gym.make("CartPole-v1")
states, actions, deltas, rewards = [], [], [], []
state, _ = env.reset()

for _ in range(5000):
    action = env.action_space.sample()
    next_state, reward, term, trunc, _ = env.step(action)
    states.append(state)
    actions.append([action])
    deltas.append(next_state - state)
    rewards.append([reward])
    state = env.reset()[0] if (term or trunc) else next_state

X = torch.tensor(np.hstack([states, actions]), dtype=torch.float32)
Y = torch.tensor(np.hstack([deltas, rewards]), dtype=torch.float32)

model = nn.Sequential(
    nn.Linear(5, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 5)
)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for epoch in range(300):
    loss = loss_fn(model(X), Y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1} | MSE Loss: {loss.item():.6f}")

s, _ = env.reset()
a = env.action_space.sample()
real_next, real_r, _, _, _ = env.step(a)

with torch.no_grad():
    out = model(torch.tensor([*s, a], dtype=torch.float32))
    pred_next = s + out[:4].numpy()  
    pred_r = out[4].item()

print("\nReal Next State:     ", real_next.round(4), f"| Reward: {real_r}")
print("Predicted Next State:", pred_next.round(4), f"| Reward: {pred_r:.2f}")