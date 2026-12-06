"""Compare REINFORCE and an Actor-Critic entropy ablation on Match."""

import csv
from pathlib import Path

import torch

from mma_ac.agent import ActorCritic, AgentConfig
from mma_ac.full_match_experiment import Match, rollout


def train(seed, method, entropy_coefficient):
    config = AgentConfig(gamma=0.99, entropy_coefficient=entropy_coefficient)
    agent = ActorCritic(config, seed)
    env = Match()
    state, _ = env.reset(seed=seed)
    episode = []
    for _ in range(6000):
        action, log_prob, entropy = agent.act(state)
        next_state, reward, done, _, _ = env.step(action)
        if method == "actor_critic":
            agent.update(state, log_prob, entropy, reward, next_state, done)
        else:
            episode.append((log_prob, entropy, reward))
            if done:
                discounted_return = 0.0
                losses = []
                for log_probability, action_entropy, observed_reward in reversed(episode):
                    discounted_return = observed_reward + config.gamma * discounted_return
                    losses.append(
                        -log_probability * discounted_return
                        - config.entropy_coefficient * action_entropy
                    )
                agent.optimizer.zero_grad()
                torch.stack(losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 5.0)
                agent.optimizer.step()
                episode.clear()
        state = env.reset()[0] if done else next_state
    return agent


def main():
    output = Path("artifacts/full_match/learning_comparison.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "entropy", "seed", "wins", "ko_wins", "draws", "losses", "win_rate"])
        for method, entropy in (("reinforce", 0.03), ("actor_critic", 0.0)):
            for seed in (11, 31, 51):
                agent = train(seed, method, entropy)
                finals = [rollout(agent, s, sampling=True)[-1] for s in range(20000, 20200)]
                wins = sum(row["reward"] == 1 for row in finals)
                draws = sum(row["reward"] == 0 for row in finals)
                writer.writerow([method, entropy, seed, wins, sum(row["ko"] for row in finals),
                                 draws, 200-wins-draws, wins/200])
                file.flush()


if __name__ == "__main__":
    main()
