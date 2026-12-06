"""Compare learning methods and entropy coefficients in the same four-action environment."""

import csv
from pathlib import Path

import torch

from mma_ac.agent import ActorCritic, AgentConfig
from mma_ac.outcome_experiment import TRAIN_GAMES, TRAINING_SEEDS, final_evaluation_seeds
from mma_ac.tactical_match import ACTIONS, TacticalMatch, evaluate

SETTINGS = (("actor_critic", .06), ("reinforce", .06), ("actor_critic", 0.0))
OUTPUT = Path("artifacts/outcome_experiment/method_comparison.csv")


def train(seed, method, entropy_coefficient):
    config = AgentConfig(action_count=len(ACTIONS), entropy_coefficient=entropy_coefficient)
    agent = ActorCritic(config, seed)
    env = TacticalMatch()
    state, _ = env.reset(seed=seed)
    steps = 0
    for _ in range(TRAIN_GAMES):
        done = False
        episode = []
        while not done:
            action, log_prob, entropy = agent.act(state)
            next_state, reward, done, _, _ = env.step(action)
            if method == "actor_critic":
                agent.update(state, log_prob, entropy, reward, next_state, done)
            else:
                episode.append((log_prob, entropy, reward))
            state = next_state
            steps += 1
        if method == "reinforce":
            discounted = 0.0
            losses = []
            for log_prob, entropy, reward in reversed(episode):
                discounted = reward + config.gamma * discounted
                losses.append(-log_prob * discounted - entropy_coefficient * entropy)
            agent.optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 5.0)
            agent.optimizer.step()
        state, _ = env.reset()
    return agent, steps


def main():
    torch.set_num_threads(1)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "entropy", "seed", "train_games", "steps",
                         "eval_games", "wins", "draws", "losses"])
        for method, entropy in SETTINGS:
            for seed in TRAINING_SEEDS:
                agent, steps = train(seed, method, entropy)
                games = evaluate(agent, final_evaluation_seeds(seed))
                wins = sum(game[-1]["result"] == 1 for game in games)
                draws = sum(game[-1]["result"] == 0 for game in games)
                writer.writerow([method, entropy, seed, TRAIN_GAMES, steps,
                                 len(games), wins, draws, len(games) - wins - draws])
                file.flush()
                print(method, entropy, seed, wins, flush=True)


if __name__ == "__main__":
    main()
