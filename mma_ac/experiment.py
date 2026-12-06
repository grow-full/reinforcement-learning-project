from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Callable

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .agent import ActorCritic, AgentConfig
from .env import MMAJudgingEnv

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
TRAIN_SEEDS = (11, 31, 51)
INTERMEDIATE_EVAL_SEEDS = tuple(range(10_000, 10_100))
FINAL_EVAL_SEEDS = tuple(range(20_000, 20_500))


def evaluate_policy(
    policy: Callable[[np.ndarray], int], seeds: tuple[int, ...] = FINAL_EVAL_SEEDS
) -> dict[str, float]:
    counts: Counter[str] = Counter()
    margins: list[int] = []
    env = MMAJudgingEnv("decision")
    for seed in seeds:
        state, _ = env.reset(seed=seed)
        terminated = False
        while not terminated:
            state, _, terminated, _, info = env.step(policy(state))
        counts[info["result"]] += 1
        margins.append(info["decision_margin"])
    n = len(seeds)
    return {
        "games": n,
        "wins": counts["win"],
        "draws": counts["draw"],
        "losses": counts["loss"],
        "win_rate": counts["win"] / n,
        "draw_rate": counts["draw"] / n,
        "loss_rate": counts["loss"] / n,
        "mean_decision_margin": float(np.mean(margins)),
    }


def train_one(
    reward_mode: str,
    seed: int,
    steps: int,
    eval_interval: int,
    eval_games: int,
    output_dir: Path,
    config: AgentConfig | None = None,
    last_turn_curriculum: float = 0.0,
) -> list[dict[str, float | int | str]]:
    torch.set_num_threads(1)
    env = MMAJudgingEnv(reward_mode)
    config = config or AgentConfig()
    agent = ActorCritic(config, seed)
    curriculum_rng = np.random.default_rng(seed + 9_999)

    def reset_training(seed_value: int | None = None) -> np.ndarray:
        scenario = (
            "last_turn_ahead" if curriculum_rng.random() < last_turn_curriculum else None
        )
        options = {"scenario": scenario} if scenario else None
        return env.reset(seed=seed_value, options=options)[0]

    state = reset_training(seed)
    rows: list[dict[str, float | int | str]] = []
    for step in range(1, steps + 1):
        action, log_prob, entropy = agent.act(state)
        next_state, reward, terminated, _, _ = env.step(action)
        agent.update(state, log_prob, entropy, reward, next_state, terminated)
        state = next_state
        if terminated:
            state = reset_training()
        if step % eval_interval == 0 or step == steps:
            metrics = evaluate_policy(
                lambda obs: agent.act(obs, deterministic=True)[0],
                INTERMEDIATE_EVAL_SEEDS[:eval_games],
            )
            row = {"reward_mode": reward_mode, "seed": seed, "step": step, **metrics}
            rows.append(row)
            print(
                f"{reward_mode:8s} seed={seed} step={step:6d} "
                f"win={metrics['win_rate']:.3f} draw={metrics['draw_rate']:.3f}"
            )
    agent.save(output_dir / "models" / f"{reward_mode}_seed{seed}.pt", reward_mode, seed, steps)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_training(args: argparse.Namespace) -> None:
    output = Path(args.output)
    seeds = tuple(args.seeds)
    curve_rows: list[dict] = []
    config = AgentConfig(
        args.learning_rate, args.gamma, args.hidden_size, args.entropy_coefficient
    )
    for reward_mode in args.reward_modes:
        for seed in seeds:
            curve_rows.extend(
                train_one(
                    reward_mode,
                    seed,
                    args.steps,
                    args.eval_interval,
                    args.eval_games,
                    output,
                    config,
                    args.last_turn_curriculum,
                )
            )
    write_csv(output / "training_curves.csv", curve_rows)
    print(f"saved training artifacts to {output}")


def discover_models(output: Path) -> list[Path]:
    return sorted((output / "models").glob("*_seed*.pt"))


def run_final_evaluation(args: argparse.Namespace) -> list[dict]:
    output = Path(args.output)
    rows: list[dict] = []
    for path in discover_models(output):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        agent = ActorCritic.load(path)
        metrics = evaluate_policy(
            lambda obs, a=agent: a.act(obs, deterministic=True)[0], FINAL_EVAL_SEEDS
        )
        rows.append(
            {"reward_mode": checkpoint["reward_mode"], "seed": checkpoint["seed"], **metrics}
        )
    rng = np.random.default_rng(2026)
    random_actions = rng.integers(0, 2, size=len(FINAL_EVAL_SEEDS) * 30)
    index = iter(random_actions.tolist())
    metrics = evaluate_policy(lambda _obs: next(index), FINAL_EVAL_SEEDS)
    rows.append({"reward_mode": "random", "seed": 2026, **metrics})
    write_csv(output / "final_results.csv", rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return rows


def plot_curves(output: Path) -> None:
    with (output / "training_curves.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"score": "#1479ff", "decision": "#ef6c35"}
    labels = {"score": "A: per-turn score reward", "decision": "B: final decision reward"}
    for mode in ("score", "decision"):
        mode_rows = [r for r in rows if r["reward_mode"] == mode]
        steps = sorted({int(r["step"]) for r in mode_rows})
        values = np.array(
            [[float(r["win_rate"]) for r in mode_rows if int(r["step"]) == s] for s in steps]
        )
        mean, std = values.mean(axis=1), values.std(axis=1)
        ax.plot(steps, mean, marker="o", color=colors[mode], label=labels[mode])
        ax.fill_between(steps, mean - std, mean + std, color=colors[mode], alpha=0.18)
    ax.set(xlabel="Training environment steps", ylabel="Decision win rate", ylim=(0, 1))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    (output / "plots").mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "plots" / "learning_curves.png", dpi=160)
    plt.close(fig)


def representative_models(output: Path) -> dict[str, Path]:
    with (output / "final_results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    selected = {}
    for mode in ("score", "decision"):
        best = max((r for r in rows if r["reward_mode"] == mode), key=lambda r: float(r["win_rate"]))
        selected[mode] = output / "models" / f"{mode}_seed{best['seed']}.pt"
    return selected


def demo_state(round_diff: int = 0, completed_margin: int = 2) -> np.ndarray:
    return np.array([1.0, 0.9, round_diff / 40.0, completed_margin / 6.0], dtype=np.float32)


def make_demo(output: Path) -> list[dict]:
    rows = []
    selected = representative_models(output)
    for mode, path in selected.items():
        agent = ActorCritic.load(path)
        probs = agent.probabilities(demo_state())
        action = int(np.argmax(probs))
        # Reconstruct the specified final-turn state. Seed 42 makes both
        # policies face the same outcome and tie-break random numbers.
        env = MMAJudgingEnv("decision")
        env.reset(seed=42)
        env.round_index = 2
        env.turn_in_round = 9
        env.round_diff = 0
        env.agent_scores = [10, 10]
        env.opponent_scores = [9, 9]
        env.total_turns = 29
        _, _, _, _, actual_info = env.step(action)
        rows.append(
            {
                "reward_mode": mode,
                "model": path.name,
                "safe_probability": float(probs[0]),
                "risky_probability": float(probs[1]),
                "greedy_action": action,
                "actual_demo_seed": 42,
                "actual_scorecard": " / ".join(
                    f"{a}-{o}" for a, o in actual_info["scorecards"]
                ),
                "actual_total": f"{actual_info['agent_total']}-{actual_info['opponent_total']}",
                "actual_result": actual_info["result"],
            }
        )
    write_csv(output / "demo_last_turn.csv", rows)

    context_rows = []
    for mode, path in selected.items():
        agent = ActorCritic.load(path)
        for label, margin in (("behind", -2), ("tied", 0), ("ahead", 2)):
            probs = agent.probabilities(demo_state(completed_margin=margin))
            context_rows.append(
                {
                    "reward_mode": mode,
                    "score_context": label,
                    "completed_margin": margin,
                    "safe_probability": float(probs[0]),
                    "risky_probability": float(probs[1]),
                    "greedy_action": int(np.argmax(probs)),
                }
            )
    write_csv(output / "demo_contexts.csv", context_rows)

    # Gym-style rollout: each frame is produced after a real env.step(). Both
    # policies receive seed 42, so their stochastic action outcomes are aligned.
    agents = {mode: ActorCritic.load(path) for mode, path in selected.items()}
    envs = {mode: MMAJudgingEnv("decision") for mode in agents}
    states = {mode: envs[mode].reset(seed=42)[0] for mode in agents}
    frames = []
    game_history = []
    for turn in range(1, 31):
        snapshots = {}
        for mode, agent in agents.items():
            probs = agent.probabilities(states[mode])
            action = int(np.argmax(probs))
            next_state, _, _, _, info = envs[mode].step(action)
            snapshots[mode] = (probs, info)
            states[mode] = next_state
        decision_info = snapshots["decision"][1]
        game_history.append(
            {
                "turn": turn,
                "probs": snapshots["decision"][0].copy(),
                "info": decision_info.copy(),
                "round_diff": envs["decision"].round_diff,
                "round_index": envs["decision"].round_index,
                "turn_in_round": envs["decision"].turn_in_round,
            }
        )

        fig, axes = plt.subplots(1, 2, figsize=(9.12, 5.12), facecolor="#0b1018")
        fig.suptitle(
            f"ACTUAL GYM ROLLOUT · seed 42 · turn {turn}/30",
            color="white",
            fontsize=17,
            fontweight="bold",
        )
        for ax, mode in zip(axes, ("score", "decision")):
            probs, info = snapshots[mode]
            env = envs[mode]
            action_name = "SAFE" if info["action"] == 0 else "RISKY"
            color = "#35a7ff" if mode == "score" else "#ff784f"
            ax.set_facecolor("#141c27")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            label = "A · PER-TURN REWARD" if mode == "score" else "B · FINAL-DECISION REWARD"
            ax.text(0.5, 0.94, label, ha="center", color=color, fontsize=12, fontweight="bold")
            current_round = min(3, env.round_index + 1)
            current_turn = env.turn_in_round if env.turn_in_round else (10 if turn % 10 == 0 else 0)
            ax.text(0.5, 0.84, f"ROUND {current_round}  ·  TURN {current_turn}/10", ha="center", color="white", fontsize=13)

            # Virtual score-difference gauge.
            ax.plot([0.12, 0.88], [0.70, 0.70], color="#526170", linewidth=8, solid_capstyle="round")
            gauge = np.clip(env.round_diff / 20.0, -1, 1)
            marker_x = 0.5 + gauge * 0.38
            ax.scatter([marker_x], [0.70], s=180, color=color, edgecolor="white", zorder=3)
            ax.text(0.5, 0.76, f"virtual round difference: {env.round_diff:+d}", ha="center", color="#dce5ed", fontsize=11)
            ax.text(0.12, 0.64, "opponent", color="#9aa8b5", fontsize=9)
            ax.text(0.88, 0.64, "agent", ha="right", color="#9aa8b5", fontsize=9)

            # Policy probabilities as horizontal bars.
            for i, (name, probability) in enumerate(zip(("SAFE", "RISKY"), probs)):
                y = 0.51 - i * 0.11
                ax.text(0.08, y, name, color="white", fontsize=10, va="center")
                ax.barh(y, probability * 0.62, left=0.25, height=0.055, color=color, alpha=0.9)
                ax.text(0.89, y, f"{probability:6.2%}", ha="right", va="center", color="white", fontsize=10)
            ax.text(
                0.5,
                0.30,
                f"selected {action_name}  →  turn change {info['turn_delta']:+d}",
                ha="center",
                color="#ffe082",
                fontsize=12,
                fontweight="bold",
            )
            cards = "  ".join(f"R{i + 1} {a}-{o}" for i, (a, o) in enumerate(info["scorecards"]))
            ax.text(0.5, 0.19, cards or "scorecard: pending", ha="center", color="#dce5ed", fontsize=11)
            if info["result"]:
                ax.text(
                    0.5,
                    0.08,
                    f"FINAL {info['agent_total']}-{info['opponent_total']} · {info['result'].upper()}",
                    ha="center",
                    color="#6ee7a8" if info["result"] == "win" else "#ffd166",
                    fontsize=15,
                    fontweight="bold",
                )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.extend([frame] * (18 if turn in (10, 20, 30) else 5))
        plt.close(fig)

    # End card for the exact last-turn state required by the specification.
    fig, ax = plt.subplots(figsize=(9.12, 5.12), facecolor="#0b1018")
    ax.set_facecolor("#0b1018")
    ax.axis("off")
    ax.text(0.5, 0.88, "REQUIRED LAST-TURN COMPARISON", ha="center", color="white", fontsize=18, fontweight="bold")
    ax.text(0.5, 0.75, "R1 10-9 · R2 10-9 · R3 final turn · virtual difference 0", ha="center", color="#dce5ed", fontsize=13)
    for i, row in enumerate(rows):
        y = 0.56 - i * 0.16
        label = "A · per-turn reward" if row["reward_mode"] == "score" else "B · final-decision reward"
        chosen = "SAFE" if row["greedy_action"] == 0 else "RISKY"
        ax.text(0.5, y, f"{label}: safe {row['safe_probability']:.3%} · risky {row['risky_probability']:.3%} → {chosen}", ha="center", color="#35a7ff" if i == 0 else "#ff784f", fontsize=13)
    actual = rows[0]
    ax.text(0.5, 0.17, f"actual env.step(), seed 42: {actual['actual_scorecard']} = {actual['actual_total']} {actual['actual_result'].upper()}", ha="center", color="#ffd166", fontsize=13, fontweight="bold")
    fig.canvas.draw()
    frames.extend([np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()] * 48)
    plt.close(fig)
    (output / "videos").mkdir(parents=True, exist_ok=True)
    # Render a compact game-like view analogous to Gym's MountainCar video.
    game_frames = []
    for snapshot in game_history:
        info = snapshot["info"]
        action = info["action"]
        delta = info["turn_delta"]
        for phase in range(4):
            fig, ax = plt.subplots(figsize=(7.2, 4), facecolor="#ece9df")
            ax.set_facecolor("#ece9df")
            ax.set_xlim(-1.15, 1.15)
            ax.set_ylim(-0.75, 0.82)
            ax.axis("off")
            # Octagon and center mark.
            angles = np.linspace(0, 2 * np.pi, 9) + np.pi / 8
            ax.plot(np.cos(angles), 0.62 * np.sin(angles), color="#28343c", linewidth=5)
            ax.add_patch(plt.Circle((0, 0), 0.13, fill=False, color="#aeb6b9", linewidth=2))
            ax.plot([-0.95, 0.95], [0, 0], color="#c6cccd", linewidth=1)

            progress = phase / 3
            if action == 1:
                agent_x = -0.48 + 0.34 * np.sin(progress * np.pi)
            else:
                agent_x = -0.48 - 0.06 * np.sin(progress * np.pi)
            opponent_x = 0.48 - (0.20 if delta < 0 else 0.04) * np.sin(progress * np.pi)
            ax.add_patch(plt.Circle((agent_x, -0.02), 0.105, color="#2d8cff", ec="#163b65", linewidth=2))
            ax.add_patch(plt.Circle((opponent_x, -0.02), 0.105, color="#ef5350", ec="#6b2323", linewidth=2))
            ax.text(agent_x, -0.02, "AI", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
            ax.text(opponent_x, -0.02, "OPP", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            if phase == 2:
                impact_x = (agent_x + opponent_x) / 2
                impact_color = "#ffd54f" if delta > 0 else "#ff7043"
                ax.scatter([impact_x], [0.02], marker="*", s=420, color=impact_color, ec="white", zorder=5)

            round_no = min(3, snapshot["round_index"] + 1)
            round_turn = snapshot["turn_in_round"] or (10 if snapshot["turn"] % 10 == 0 else 0)
            action_name = "RISKY" if action == 1 else "SAFE"
            outcome = "SUCCESS" if delta > 0 else "FAILED"
            ax.text(-1.08, 0.73, f"Fictional MMA · R{round_no} T{round_turn:02d} · step {snapshot['turn']:02d}/30", fontsize=13, fontweight="bold", family="monospace")
            ax.text(-1.08, 0.61, f"action {action_name} · {outcome} · change {delta:+d}", fontsize=11, family="monospace", color="#1769aa" if delta > 0 else "#c62828")
            ax.text(-1.08, -0.69, f"round difference {snapshot['round_diff']:+d}   policy: safe {snapshot['probs'][0]:.1%} / risky {snapshot['probs'][1]:.1%}", fontsize=10, family="monospace")
            cards = "  ".join(f"R{i + 1} {a}-{o}" for i, (a, o) in enumerate(info["scorecards"]))
            if cards:
                ax.text(1.08, 0.61, cards, ha="right", fontsize=10, family="monospace")
            if info["result"]:
                ax.text(0, -0.49, f"FINAL {info['agent_total']}-{info['opponent_total']} · {info['result'].upper()}", ha="center", fontsize=18, fontweight="bold", color="#177245" if info["result"] == "win" else "#b26a00")
            fig.tight_layout(pad=0)
            fig.canvas.draw()
            game_frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
            plt.close(fig)
    game_frames.extend([game_frames[-1]] * 30)
    imageio.mimsave(output / "videos" / "evaluation.mp4", game_frames, fps=30, quality=8)
    # Detailed two-policy comparison and required last-turn state.
    imageio.mimsave(output / "videos" / "last_turn_demo.mp4", frames, fps=12, quality=8)
    # Presentation cut: game-like rollout first, then the detailed comparison.
    comparison_frames_30fps = [
        np.asarray(
            Image.fromarray(frames[min(int(i * 12 / 30), len(frames) - 1)]).resize(
                (720, 400), Image.Resampling.LANCZOS
            )
        )
        for i in range(round(len(frames) * 30 / 12))
    ]
    imageio.mimsave(
        output / "videos" / "presentation_demo.mp4",
        game_frames + comparison_frames_30fps,
        fps=30,
        quality=8,
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--steps", type=int, default=60_000)
    train.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    train.add_argument("--eval-interval", type=int, default=10_000)
    train.add_argument("--eval-games", type=int, default=100)
    train.add_argument("--output", default=str(ARTIFACTS))
    train.add_argument("--reward-modes", nargs="+", choices=("score", "decision"), default=["score", "decision"])
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--gamma", type=float, default=0.99)
    train.add_argument("--hidden-size", type=int, default=64)
    train.add_argument("--last-turn-curriculum", type=float, default=0.0)
    train.add_argument("--entropy-coefficient", type=float, default=0.0)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--output", default=str(ARTIFACTS))
    plot = sub.add_parser("plot")
    plot.add_argument("--output", default=str(ARTIFACTS))
    demo = sub.add_parser("demo")
    demo.add_argument("--output", default=str(ARTIFACTS))
    all_cmd = sub.add_parser("all")
    all_cmd.add_argument("--steps", type=int, default=60_000)
    all_cmd.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    all_cmd.add_argument("--eval-interval", type=int, default=10_000)
    all_cmd.add_argument("--eval-games", type=int, default=100)
    all_cmd.add_argument("--output", default=str(ARTIFACTS))
    all_cmd.add_argument("--reward-modes", nargs="+", choices=("score", "decision"), default=["score", "decision"])
    all_cmd.add_argument("--learning-rate", type=float, default=3e-4)
    all_cmd.add_argument("--gamma", type=float, default=0.99)
    all_cmd.add_argument("--hidden-size", type=int, default=64)
    all_cmd.add_argument("--last-turn-curriculum", type=float, default=0.0)
    all_cmd.add_argument("--entropy-coefficient", type=float, default=0.0)
    args = parser.parse_args()
    if args.command in {"train", "all"}:
        run_training(args)
    if args.command in {"evaluate", "all"}:
        run_final_evaluation(args)
    if args.command in {"plot", "all"}:
        plot_curves(Path(args.output))
    if args.command in {"demo", "all"}:
        print(json.dumps(make_demo(Path(args.output)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

