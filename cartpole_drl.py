import gymnasium as gym
import time
import torch 
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

device = torch.device("cpu")

env = gym.make("CartPole-v1")

# class ActorCritic(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.fc_1 = nn.Linear(4,64)
#         self.actor = nn.Linear(64,2)
#         self.critic = nn.Linear(64,1) 

#     def forward(self, x):
#         h = F.relu(self.fc_1(x))
#         probs = F.softmax(self.actor(h), dim=-1)
#         value = self.critic(h)
#         return probs, value

actor = nn.Sequential(
    nn.Linear(4, 64),
    nn.ReLU(),
    nn.Linear(64, 2),
    nn.Softmax(dim=-1)
).to(device)

critic = nn.Sequential(
    nn.Linear(4, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
).to(device)

actor_optim = optim.Adam(actor.parameters(), lr=0.002)
critic_optim = optim.Adam(critic.parameters(), lr=0.005)
GAMMA = 0.99 
REPLAYS = 4
LIM = 0.2

recent_scores = []

for episode in range(1, 1001):
    state, info = env.reset()

    saved_states = []
    saved_actions = []
    old_chances = []
    critic_guesses = []
    rewards = []

    while True:
        state_t = torch.tensor(state, dtype=torch.float32, device=device)

        with torch.no_grad():
            
                probs = actor(state_t)
                guess = critic(state_t)
        
                dist = Categorical(probs)
                action = dist.sample()
                chance = dist.log_prob(action)
                
        saved_states.append(state_t)
        saved_actions.append(action)
        old_chances.append(chance)
        critic_guesses.append(guess.squeeze())

        state, reward, terminated, truncated, info = env.step(action.item())
        rewards.append(reward)

        if terminated or truncated:
            break

    returns = []
    G = 0.0
    
    for r in reversed(rewards):
        G = r + GAMMA * G
        returns.insert(0, G)

    states_t = torch.stack(saved_states)
    actions_t = torch.stack(saved_actions)
    old_chances_t = torch.stack(old_chances).detach()
    guesses_t = torch.stack(critic_guesses)
    real_scores_t = torch.tensor(returns, dtype=torch.float32, device=device)

    surprise = real_scores_t - guesses_t
    surprise = (surprise - surprise.mean()) / (surprise.std() + 1e-8)

    for i in range(REPLAYS):

        new_probs = actor(states_t)
        new_dist = Categorical(new_probs)
        new_chances = new_dist.log_prob(actions_t)

        ratio = torch.exp(new_chances - old_chances_t)

        unclipped = ratio * surprise
        clipped = torch.clamp(ratio, 1.0 - LIM, 1.0 + LIM) * surprise
        actor_loss = -torch.min(unclipped, clipped).mean()

        actor_optim.zero_grad()
        actor_loss.backward()
        actor_optim.step()

        new_guesses = critic(states_t).squeeze(-1)
        critic_loss = F.smooth_l1_loss(new_guesses, real_scores_t)

        critic_optim.zero_grad()
        critic_loss.backward()
        critic_optim.step()

    recent_scores.append(len(rewards))
    if episode % 25 == 0:
        avg_score = sum(recent_scores[-25:]) / 25
        print(f"Episode {episode:3d} | Last Ep: {len(rewards):3d} | Avg of last 25: {avg_score:.1f}")

env.close()

print("\nTraining finished! Opening live window...")
eval_env = gym.make("CartPole-v1", render_mode="human")
actor.eval()

for game in range(1, 4):
    state, info = eval_env.reset()
    total_steps = 0

    while True:
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=device)
            probs = actor(state_t)
            action = torch.argmax(probs).item() # Pick the highest % button

        state, reward, terminated, truncated, info = eval_env.step(action)
        total_steps += 1

        if terminated or truncated:
            print(f"Live Game {game} | Balanced for: {total_steps} steps!")
            break

eval_env.close()