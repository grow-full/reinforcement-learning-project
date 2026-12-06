from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class Actor(nn.Module):
    def __init__(self, hidden_size: int = 64, action_count: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, hidden_size), nn.Tanh(), nn.Linear(hidden_size, action_count))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class Critic(nn.Module):
    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


@dataclass
class AgentConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    hidden_size: int = 64
    entropy_coefficient: float = 0.0
    action_count: int = 2


class ActorCritic:
    def __init__(self, config: AgentConfig, seed: int, device: str = "cpu") -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.config = config
        self.device = torch.device(device)
        self.actor = Actor(config.hidden_size, config.action_count).to(self.device)
        self.critic = Critic(config.hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=config.learning_rate
        )

    def probabilities(self, state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = self.actor(torch.as_tensor(state, dtype=torch.float32, device=self.device))
            return torch.softmax(logits, dim=-1).cpu().numpy()

    def act(
        self, state: np.ndarray, deterministic: bool = False
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        distribution = Categorical(logits=self.actor(state_t))
        action = torch.argmax(distribution.logits) if deterministic else distribution.sample()
        return int(action.item()), distribution.log_prob(action), distribution.entropy()

    def update(
        self,
        state: np.ndarray,
        log_prob: torch.Tensor,
        entropy: torch.Tensor,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> tuple[float, float]:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        next_state_t = torch.as_tensor(next_state, dtype=torch.float32, device=self.device)
        value = self.critic(state_t)
        with torch.no_grad():
            next_value = self.critic(next_state_t)
            target = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
            target = target + self.config.gamma * (1.0 - float(terminated)) * next_value
        td_error = target - value
        actor_loss = (
            -log_prob * td_error.detach()
            - self.config.entropy_coefficient * entropy
        )
        critic_loss = td_error.square()
        loss = actor_loss + critic_loss
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.critic.parameters()), 5.0
        )
        self.optimizer.step()
        return float(actor_loss.item()), float(critic_loss.item())

    def save(self, path: Path, reward_mode: str, seed: int, steps: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": vars(self.config),
                "reward_mode": reward_mode,
                "seed": seed,
                "steps": steps,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "ActorCritic":
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        agent = cls(AgentConfig(**checkpoint["config"]), checkpoint["seed"], device)
        agent.actor.load_state_dict(checkpoint["actor"])
        agent.critic.load_state_dict(checkpoint["critic"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        return agent

