import gymnasium as gym
import time
import torch 
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env = gym.make("CartPole-v1")

model = nn.Sequential(
    nn.Linear(4, 32),
    nn.ReLU(),
    nn.Linear(32, 2),
    nn.Softmax(dim=-1)
).to(device)

optimizer = optim.Adam(model.parameters(), lr = 0.003)
GAMMA = 0.99 

for episode in range(400):
    state, info = env.reset()

    log_probs = []
    rewards= []

    while True:
        state_t = torch.tensor(state, dtype=torch.float32).to(device)

        probs = model(state_t)

        dist = Categorical(probs)
        action = dist.sample()

        log_probs.append(dist.log_prob(action))

        state, reward, terminated, truncated, info = env.step(action.item())
        rewards.append(reward)

        if terminated or truncated: 
            break

    returns = []
    G = 0.0
    
    for r in reversed(rewards):
        G = r + GAMMA * G
        returns.insert(0, G)

    returns = torch.tensor(returns, dtype=torch.float32).to(device)

    returns = (returns - returns.mean()) / (returns.std() + 1e-8) # normalization

    loss = 0
    for log_prob, G_t in zip(log_probs, returns):
        loss += -log_prob * G_t

    loss = loss / len(rewards)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if episode % 25 == 0:
        print(f"Episode {episode:3d} | Stick stayed up for: {len(rewards):3d} steps")

env.close()

# --- LIVE EVALUATION: Watch the trained agent play 3 games! ---
print("\nTraining finished! Opening live window...")
eval_env = gym.make("CartPole-v1", render_mode="human")
model.eval() # Set network to evaluation mode

for game in range(1, 4):
    state, info = eval_env.reset()
    total_steps = 0

    while True:
        # 1. No gradients needed for live inference
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=device)
            probs = model(state_t)
            
            # 2. Greedy action: pick the button with the highest probability (no coin flip!)
            action = torch.argmax(probs).item()

        # 3. Step the visual environment (Gymnasium automatically locks this to 50 FPS)
        state, reward, terminated, truncated, info = eval_env.step(action)
        total_steps += 1

        if terminated or truncated:
            print(f"Live Game {game} | Balanced for: {total_steps} steps!")
            break

eval_env.close()