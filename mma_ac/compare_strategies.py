"""Compare two fixed strategies on paired full-match seeds."""

import csv
from pathlib import Path

from mma_ac.full_match_experiment import Match


def aggressive(env):
    """Open each round with points, then seek a KO if not ahead."""
    if env.turn % 3 == 0 or env.margin > 0:
        return 1
    return 0


def stable(env):
    """Play for points while a decision win remains possible."""
    remaining = len(env.rolls) - env.turn
    return 1 if env.margin + remaining > 0 else 0


def always_ko(_env):
    return 0


def always_decision(_env):
    return 1


def evaluate(seed, choose):
    env = Match()
    env.reset(seed=seed)
    while True:
        _, reward, done, _, info = env.step(choose(env))
        if done:
            return reward, info["ko"]


def main():
    games = 10000
    output = Path("artifacts/full_match/strategy_comparison.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["strategy", "games", "ko_wins", "decision_wins",
                         "draws", "losses", "win_rate"])
        strategies = {
            "aggressive_ko": always_ko,
            "stable_decision": always_decision,
            "aggressive_contextual": aggressive,
            "stable_contextual": stable,
        }
        for strategy, choose in strategies.items():
            results = [evaluate(seed, choose) for seed in range(40000, 40000 + games)]
            ko_wins = sum(ko for _, ko in results)
            wins = sum(reward == 1 for reward, _ in results)
            draws = sum(reward == 0 for reward, _ in results)
            writer.writerow([strategy, games, ko_wins, wins-ko_wins,
                             draws, games-wins-draws, wins/games])


if __name__ == "__main__":
    main()
