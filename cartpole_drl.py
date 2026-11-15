import gymnasium as gym
import time
import torch 
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

device = torch.device("cpu")

env = gym.make("CartPole-v1")

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_1 = nn.Linear(4,64)
        self.actor = nn.Linear(64,2)
        self.critic = nn.Linear(64,1) 

    def forward(self, x):
        h = F.relu(self.fc_1(x))
        probs = F.softmax(self.actor(h), dim=-1)
        value = self.critic(h)
        return probs, value


model = ActorCritic().to(device)   
optimizer = optim.Adam(model.parameters(), lr = 0.003)
GAMMA = 0.99 

recent_scores = []

for episode in range(1, 1001):
    state, info = env.reset()

    log_probs = []
    values = []
    rewards= []

    while True:
        state_t = torch.tensor(state, dtype=torch.float32).to(device)

        probs, value = model(state_t)

        dist = Categorical(probs)
        action = dist.sample()

        log_probs.append(dist.log_prob(action))
        values.append(value.squeeze())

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
    log_probs = torch.stack(log_probs)
    values = torch.stack(values)

    advantages = returns - values.detach()

    actor_loss = -(log_probs * advantages).mean()

    critic_loss = F.mse_loss(values, returns)

    loss = actor_loss + 0.5 * critic_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    recent_scores.append(len(rewards))
    if episode % 25 == 0:
        avg_score = sum(recent_scores[-25:]) / 25
        print(f"Episode {episode:3d} | Last Ep: {len(rewards):3d} | Avg of last 25: {avg_score:.1f}")

env.close()

eval_env = gym.make("CartPole-v1", render_mode="human")
model.eval()

for game in range(1, 4):
    state, info = eval_env.reset()
    total_steps = 0

    while True:
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=device)
            probs, _ = model(state_t) 
            action = torch.argmax(probs).item()

        state, reward, terminated, truncated, info = eval_env.step(action)
        total_steps += 1

        if terminated or truncated:
            print(f"Live Game {game} | Balanced for: {total_steps} steps!")
            break

eval_env.close()