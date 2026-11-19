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

# --- RUNG 2: MPC PLANNER (Drop this right after Rung 1) ---
def plan_action(state, num_plans=100, horizon=15):
    with torch.no_grad():
        # 1. Create 100 random 15-step action plans (0s and 1s)
        plans = torch.randint(0, 2, (num_plans, horizon))
        # 2. Clone the current real state 100 times so we can dream in parallel
        sim_states = torch.tensor(state, dtype=torch.float32).repeat(num_plans, 1)
        costs = torch.zeros(num_plans)

        # 3. Dream 15 steps into the future inside the World Model
        for t in range(horizon):
            inp = torch.cat([sim_states, plans[:, t:t+1].float()], dim=1)
            sim_states = sim_states + model(inp)[:, :4]  # Feed guess back in!
            # Score the dream: punish pole tilt (index 2) and cart drifting (index 0)
            costs += sim_states[:, 2].abs() + 0.1 * sim_states[:, 0].abs()

        # 4. Pick the winning plan, and return ONLY its very first action
        best_plan = torch.argmin(costs)
        return plans[best_plan, 0].item()

# Test the MPC controller in the real Gymnasium environment
state, _ = env.reset()
total_reward = 0
for _ in range(500):
    action = plan_action(state)
    state, reward, term, trunc, _ = env.step(action)
    total_reward += reward
    if term or trunc:
        break

print(f"\nMPC Survived: {int(total_reward)} / 500 steps (with ZERO RL training!)")