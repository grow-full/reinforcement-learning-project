"""Train one agent against a fixed scoring opponent in an abstract game."""

import csv
from pathlib import Path

import gymnasium as gym
import numpy as np

from mma_ac.agent import ActorCritic, AgentConfig


class Match(gym.Env):
    action_space = gym.spaces.Discrete(2)
    observation_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)

    def observe(self):
        return np.array([self.turn / 9, self.turn % 3 / 3,
                         np.clip(self.margin / 9, -1, 1), (9-self.turn)/9],
                        dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.turn = self.margin = 0
        self.agent_total = self.opponent_total = 0
        self.rolls = self.np_random.random((9, 3))
        return self.observe(), {}

    def step(self, action):
        ko_roll, agent_roll, opponent_roll = self.rolls[self.turn]
        self.turn += 1
        ko = action == 0 and ko_roll < 0.16
        opponent_points = int(not ko and opponent_roll < 0.38)
        agent_points = int(not ko and action == 1 and agent_roll < 0.72)
        self.agent_total += agent_points
        self.opponent_total += opponent_points
        self.margin += agent_points - opponent_points
        done = ko or self.turn == 9
        reward = 1 if ko else int(np.sign(self.margin)) if done else 0
        return self.observe(), reward, done, False, {
            "round": (self.turn-1)//3+1, "turn": self.turn, "ko": ko,
            "margin": self.margin, "agent_points": agent_points,
            "opponent_points": opponent_points, "done": done, "reward": reward,
        }


def rollout(agent, seed, sampling=False):
    env = Match()
    state, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 300000)
    history = []
    while True:
        probs = agent.probabilities(state)
        action = int(rng.random() >= probs[0]) if sampling else int(np.argmax(probs))
        state, _, done, _, info = env.step(action)
        history.append({**info, "action": action, "ko_probability": float(probs[0])})
        if done:
            return history


def main():
    out = Path("artifacts/full_match")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "learning_curve.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "step", "wins", "draws", "losses", "ko_wins", "win_rate"])
        for seed in (11, 31, 51):
            agent = ActorCritic(AgentConfig(gamma=0.99, entropy_coefficient=0.03), seed)
            agent.save(out / f"before_{seed}.pt", "full_match", seed, 0)
            env = Match()
            state, _ = env.reset(seed=seed)
            for step in range(6001):
                if step % 500 == 0:
                    finals = [rollout(agent, s, sampling=True)[-1] for s in range(20000, 20200)]
                    wins = sum(row["reward"] == 1 for row in finals)
                    draws = sum(row["reward"] == 0 for row in finals)
                    writer.writerow([seed, step, wins, draws, 200-wins-draws,
                                     sum(row["ko"] for row in finals), wins/200])
                    f.flush()
                if step == 6000:
                    break
                action, log_prob, entropy = agent.act(state)
                next_state, reward, done, _, _ = env.step(action)
                agent.update(state, log_prob, entropy, reward, next_state, done)
                state = env.reset()[0] if done else next_state
            agent.save(out / f"after_{seed}.pt", "full_match", seed, 6000)


if __name__ == "__main__":
    main()
