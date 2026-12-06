"""Train a policy in an abstract KO-versus-decision scoring game."""

import csv
from pathlib import Path

import numpy as np

from mma_ac.agent import ActorCritic, AgentConfig


def observation(remaining, margin):
    return np.array([remaining / 6, np.clip(margin / 2, -1, 1), 0, 0], dtype=np.float32)


def main():
    output = Path("artifacts/ko_decision_demo")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "last_turn.csv").open("w", newline="") as file, (
        output / "policy_progress.csv"
    ).open("w", newline="") as progress_file:
        writer = csv.writer(file)
        writer.writerow(["seed", "margin", "ko_before", "ko_after", "decision_after"])
        progress = csv.writer(progress_file)
        progress.writerow(["seed", "step", "margin", "ko_probability"])
        for seed in (11, 31, 51):
            rng = np.random.default_rng(seed)
            agent = ActorCritic(AgentConfig(gamma=1.0, entropy_coefficient=0.15), seed)
            margins = (-2, 0, 2)
            before = {m: agent.probabilities(observation(1, m))[0] for m in margins}
            for m, probability in before.items():
                progress.writerow([seed, 0, m, probability])
            remaining, margin = 1, int(rng.choice(margins))
            for step in range(1, 6001):
                state = observation(remaining, margin)
                action, log_prob, entropy = agent.act(state)
                remaining -= 1
                draw = rng.random()
                ko = action == 0 and draw < 0.25
                if action == 0 and not ko:
                    margin -= 1
                if action == 1:
                    margin += 1 if draw < 0.55 else -1
                done = ko or remaining == 0
                reward = 1 if ko else int(np.sign(margin)) if done else 0
                agent.update(state, log_prob, entropy, reward, observation(remaining, margin), done)
                if done:
                    remaining, margin = 1, int(rng.choice(margins))
                if step % 500 == 0:
                    for m in margins:
                        progress.writerow([seed, step, m, agent.probabilities(observation(1, m))[0]])
            agent.save(output / f"seed{seed}.pt", "ko_decision", seed, 6000)
            for margin in margins:
                ko, decision = agent.probabilities(observation(1, margin))
                writer.writerow([seed, margin, before[margin], ko, decision])
            file.flush()


if __name__ == "__main__":
    main()
