"""Train and evaluate a tactical policy using only the match outcome."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
import torch

from mma_ac.agent import ActorCritic
from mma_ac.tactical_match import (
    ACTIONS, MATCH_TURNS, SECONDS_PER_TURN, TURNS_PER_ROUND,
    TacticalMatch, evaluate, make_agent,
)

TRAINING_SEEDS = (11, 31, 51)
TRAIN_GAMES = 5000
OUTCOME = "outcome_only"


def train(seed, training_games, writer, checkpoint_writer, match_writer, training_writer):
    seed_index = TRAINING_SEEDS.index(seed)
    evaluation_seeds = range(20000 + seed_index, 21000, len(TRAINING_SEEDS))
    agent = make_agent(seed)
    env = TacticalMatch()
    state, _ = env.reset(seed=seed)
    checkpoints = []
    step = 0
    outcomes = []
    batch_actions = Counter()
    match_actions = []
    final = None
    for completed in range(training_games + 1):
        if completed % 250 == 0 or completed == training_games:
            games = evaluate(agent, evaluation_seeds)
            for match_seed, game in zip(evaluation_seeds, games):
                match_writer.writerow([completed, match_seed, game[-1]["result"]])
            writer.writerow([seed, completed, step, len(games),
                             sum(game[-1]["result"] == 1 for game in games)])
            if seed == TRAINING_SEEDS[0]:
                ahead = np.array(
                    [(MATCH_TURNS - 1) / MATCH_TURNS, 1 / TURNS_PER_ROUND, 0, 0],
                    dtype=np.float32,
                )
                checkpoints.append((completed, [game[-1] for game in games],
                                    agent.probabilities(ahead)))
        if completed and completed % 10 == 0:
            training_writer.writerow([
                seed, completed, step, outcomes.count(1), outcomes.count(0),
                outcomes.count(-1), final["cards"], final["ko"], final["result"],
                *(batch_actions[action] for action in ACTIONS), " ".join(match_actions),
            ])
            outcomes.clear()
            batch_actions.clear()
        if completed == training_games:
            break
        done = False
        match_actions = []
        while not done:
            action, log_prob, entropy = agent.act(state)
            next_state, reward, done, _, final = env.step(action)
            match_actions.append(ACTIONS[action])
            batch_actions[ACTIONS[action]] += 1
            agent.update(state, log_prob, entropy, reward, next_state, done)
            state = next_state
            step += 1
        outcomes.append(reward)
        state = env.reset()[0]

    if checkpoints:
        # Keep the same evaluation game at every step. Pick a replay whose
        # outcome and scorecard illustrate more than one checkpoint result.
        def variety(finals):
            return (len({(final["ko"], final["result"]) for final in finals}),
                    len({final["cards"] for final in finals}))

        fixed_game = max(
            range(len(checkpoints[0][1])),
            key=lambda index: variety([finals[index] for _, finals, _ in checkpoints]),
        )
        for completed, finals, probabilities in checkpoints:
            final = finals[fixed_game]
            checkpoint_writer.writerow([
                completed, seed, evaluation_seeds[fixed_game], final["cards"], final["ko"], final["result"],
                *probabilities,
            ])
    return agent, step


def final_evaluation_seeds(seed):
    """Partition 5,000 distinct game seeds across the three training seeds."""
    seed_index = TRAINING_SEEDS.index(seed)
    bounds = (40000, 41667, 43334, 45000)
    return range(bounds[seed_index], bounds[seed_index + 1])


def summarize(agent, policy, seed, writer, replay_writer=None, match_writer=None):
    evaluation_seeds = final_evaluation_seeds(seed)
    games = evaluate(agent, evaluation_seeds)
    if match_writer is not None:
        for match_seed, game in zip(evaluation_seeds, games):
            match_writer.writerow([seed, match_seed, game[-1]["result"]])
    if replay_writer is not None:
        recorded = set()
        for match_seed, game in zip(evaluation_seeds, games):
            final = game[-1]
            if final["result"] != 1 or final["ko"] in recorded:
                continue
            recorded.add(final["ko"])
            for turn in game:
                replay_writer.writerow([
                    seed, match_seed, "ko" if final["ko"] else "decision",
                    turn["turn"], turn["round"], turn["round_elapsed_seconds"],
                    turn["action"], turn["prior_pressure"],
                    turn["own_points"], turn["opponent_points"], turn["cards"],
                ])
            if len(recorded) == 2:
                break
    finals = [game[-1] for game in games]
    wins = sum(final["result"] == 1 for final in finals)
    draws = sum(final["result"] == 0 for final in finals)
    ko_wins = sum(final["ko"] for final in finals)
    writer.writerow([policy, seed, len(games), wins, draws, len(games) - wins - draws,
                     ko_wins, wins - ko_wins])


def probe(agent, seed, writer):
    # Two completed rounds have a net score of zero. On turn 8 the first two
    # actions this round can both be pressure builds, or both be point actions.
    # Either pair allows net margins -1, 0 and +1 with positive probability.
    final_round_start = MATCH_TURNS - TURNS_PER_ROUND
    for turn in (MATCH_TURNS - 2, MATCH_TURNS - 1):
        for pressure in range(turn - final_round_start + 1):
            for margin in (-1, 0, 1):
                state = np.array(
                    [turn / MATCH_TURNS, margin / TURNS_PER_ROUND, 0, pressure / 2],
                    dtype=np.float32,
                )
                turns_left = MATCH_TURNS - turn
                writer.writerow([
                    seed, turns_left, turns_left * SECONDS_PER_TURN,
                    margin, pressure, *agent.probabilities(state),
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-games", type=int, default=TRAIN_GAMES)
    parser.add_argument("--output", type=Path, default=Path("artifacts/outcome_experiment"))
    parser.add_argument("--baselines", type=Path, default=Path("artifacts/tactical_match"))
    args = parser.parse_args()
    if args.training_games < 10 or args.training_games % 10:
        parser.error("--training-games must be a positive multiple of 10")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)

    with (
        (args.output / "learning_curve.csv").open("w", newline="") as curve_file,
        (args.output / "evaluation.csv").open("w", newline="") as evaluation_file,
        (args.output / "action_probabilities.csv").open("w", newline="") as probe_file,
        (args.output / "replays.csv").open("w", newline="") as replay_file,
        (args.output / "checkpoint_scorecards.csv").open("w", newline="") as checkpoint_file,
        (args.output / "checkpoint_games.csv").open("w", newline="") as match_file,
        (args.output / "final_games.csv").open("w", newline="") as final_file,
        (args.output / "training_batches.csv").open("w", newline="") as training_file,
    ):
        curve_writer = csv.writer(curve_file)
        curve_writer.writerow(["seed", "training_games", "step", "games", "wins"])
        evaluation_writer = csv.writer(evaluation_file)
        evaluation_writer.writerow(["policy", "seed", "games", "wins", "draws", "losses",
                                   "ko_wins", "decision_wins"])
        probe_writer = csv.writer(probe_file)
        probe_writer.writerow(["seed", "turns_left", "seconds_left", "round_margin", "pressure", *ACTIONS])

        replay_writer = csv.writer(replay_file)
        replay_writer.writerow(["seed", "match_seed", "win_type", "turn", "round",
                                "round_elapsed_seconds", "action",
                                "prior_pressure", "own_points", "opponent_points", "cards"])

        checkpoint_writer = csv.writer(checkpoint_file)
        checkpoint_writer.writerow(["training_games", "seed", "match_seed", "cards", "ko", "result", *ACTIONS])

        match_writer = csv.writer(match_file)
        match_writer.writerow(["training_games", "match_seed", "result"])
        final_writer = csv.writer(final_file)
        final_writer.writerow(["seed", "match_seed", "result"])
        training_writer = csv.writer(training_file)
        training_writer.writerow(["seed", "training_games", "step", "wins", "draws",
                                  "losses", "cards", "ko", "result", *ACTIONS, "match_actions"])
        for seed in TRAINING_SEEDS:
            agent, steps = train(seed, args.training_games, curve_writer, checkpoint_writer,
                                 match_writer, training_writer)
            agent.save(args.output / f"{OUTCOME}_{seed}.pt", OUTCOME, seed, steps)
            summarize(agent, OUTCOME, seed, evaluation_writer, replay_writer, final_writer)
            probe(agent, seed, probe_writer)
            for policy in ("ko_first", "decision_first"):
                baseline = ActorCritic.load(args.baselines / f"{policy}_{seed}.pt")
                summarize(baseline, policy, seed, evaluation_writer)
            print(f"Completed training and evaluation for seed {seed}", flush=True)


if __name__ == "__main__":
    main()
