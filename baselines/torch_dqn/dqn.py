"""CUDA-ready PyTorch DQN implementation for classic-control tasks.

This module intentionally depends on Gymnasium and PyTorch instead of the
legacy TensorFlow 1 graph stack used by the original algorithms in this repo.
It provides a compact, modern baseline that can run on CPU or CUDA devices.
"""

from __future__ import annotations

import os

# Optimizer construction in recent PyTorch releases can import torch._dynamo,
# which probes Triton. Some CPU-only or Python 3.12 environments have a broken
# Triton extension that segfaults during that probe. The DQN baseline does not
# use torch.compile, so disable the compile stack before importing torch.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, Tuple

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


class QNetwork(nn.Module):
    """Small MLP Q-network suitable for low-dimensional observations."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: Iterable[int] = (128, 128)):
        super().__init__()
        layers = []
        last_dim = obs_dim
        for hidden_size in hidden_sizes:
            layers.extend([nn.Linear(last_dim, hidden_size), nn.ReLU()])
            last_dim = hidden_size
        layers.append(nn.Linear(last_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)


class ReplayBuffer:
    """Fixed-size replay buffer backed by a deque."""

    def __init__(self, capacity: int):
        self._storage: Deque[Transition] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._storage)

    def add(self, transition: Transition) -> None:
        self._storage.append(transition)

    def sample(self, batch_size: int, device: torch.device):
        batch = random.sample(self._storage, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device),
            torch.as_tensor(actions, dtype=torch.long, device=device).unsqueeze(1),
            torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
            torch.as_tensor(np.asarray(next_obs), dtype=torch.float32, device=device),
            torch.as_tensor(dones, dtype=torch.float32, device=device).unsqueeze(1),
        )


@dataclass
class DQNConfig:
    env_id: str = "CartPole-v1"
    total_steps: int = 20_000
    learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    train_frequency: int = 4
    target_update_frequency: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10_000
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class DQNAgent:
    """DQN trainer with a target network and epsilon-greedy exploration."""

    def __init__(self, env: gym.Env, config: DQNConfig):
        if not isinstance(env.observation_space, gym.spaces.Box) or len(env.observation_space.shape) != 1:
            raise ValueError("torch_dqn currently expects a flat Box observation space")
        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise ValueError("torch_dqn currently expects a Discrete action space")

        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(env.action_space.n)
        self.policy = QNetwork(obs_dim, action_dim).to(self.device)
        self.target = QNetwork(obs_dim, action_dim).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=config.learning_rate)
        self.replay = ReplayBuffer(config.buffer_size)

    def epsilon(self, step: int) -> float:
        fraction = min(1.0, step / self.config.epsilon_decay_steps)
        return self.config.epsilon_start + fraction * (self.config.epsilon_end - self.config.epsilon_start)

    @torch.no_grad()
    def act(self, observation: np.ndarray, step: int) -> int:
        if random.random() < self.epsilon(step):
            return int(self.env.action_space.sample())
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.policy(obs).argmax(dim=1).item())

    def optimize(self) -> float | None:
        if len(self.replay) < self.config.batch_size:
            return None
        obs, actions, rewards, next_obs, dones = self.replay.sample(self.config.batch_size, self.device)
        q_values = self.policy(obs).gather(1, actions)
        with torch.no_grad():
            next_q_values = self.target(next_obs).max(dim=1, keepdim=True).values
            targets = rewards + self.config.gamma * (1.0 - dones) * next_q_values
        loss = F.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())


def train(config: DQNConfig) -> DQNAgent:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    env = gym.make(config.env_id)
    env.action_space.seed(config.seed)
    agent = DQNAgent(env, config)
    obs, _ = env.reset(seed=config.seed)
    episode_return = 0.0
    for step in range(config.total_steps):
        action = agent.act(obs, step)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        agent.replay.add((obs, action, float(reward), next_obs, done))
        obs = next_obs
        episode_return += float(reward)
        if done:
            print(f"step={step} return={episode_return:.1f} epsilon={agent.epsilon(step):.3f}")
            obs, _ = env.reset()
            episode_return = 0.0
        if step >= config.learning_starts and step % config.train_frequency == 0:
            agent.optimize()
        if step % config.target_update_frequency == 0:
            agent.target.load_state_dict(agent.policy.state_dict())
    env.close()
    return agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PyTorch DQN baseline")
    parser.add_argument("--env", dest="env_id", default=DQNConfig.env_id)
    parser.add_argument("--total-steps", type=int, default=DQNConfig.total_steps)
    parser.add_argument("--device", default=DQNConfig.device)
    parser.add_argument("--seed", type=int, default=DQNConfig.seed)
    args = parser.parse_args()
    train(DQNConfig(env_id=args.env_id, total_steps=args.total_steps, device=args.device, seed=args.seed))


if __name__ == "__main__":
    main()
