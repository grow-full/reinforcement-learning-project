"""Render the scorecard and learning charts for the outcome-only policy."""

import ast
import csv
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np

from mma_ac.tactical_match import ACTIONS

OUTPUT = Path("artifacts/outcome_experiment")
LABELS = ("압박 쌓기", "KO 시도", "득점 운영", "리드 보호")
COLORS = ("#8a7269", "#c45424", "#2457a6", "#267967")


def rows(name):
    with (OUTPUT / name).open() as file:
        return list(csv.DictReader(file))


def learning_chart(ax):
    training = defaultdict(int)
    for row in rows("training_batches.csv"):
        training[int(row["training_games"])] += int(row["wins"])
    completed = sorted(training)
    cumulative = np.cumsum([training[games] for games in completed])
    ax.plot(completed, cumulative / (np.array(completed) * 3) * 100, color=COLORS[3],
            label="학습 경기 누적 승률")

    evaluation = defaultdict(lambda: [0, 0])
    for row in rows("learning_curve.csv"):
        point = evaluation[int(row["training_games"])]
        point[0] += int(row["wins"])
        point[1] += int(row["games"])
    checkpoints = sorted(evaluation)
    rates = [evaluation[games][0] / evaluation[games][1] * 100 for games in checkpoints]
    ax.plot(checkpoints, rates, color=COLORS[2], label="학습 중 별도 평가 승률")
    ax.scatter([checkpoints[0], checkpoints[-1]], [rates[0], rates[-1]], color=COLORS[2], zorder=3)
    for games, rate in ((checkpoints[0], rates[0]), (checkpoints[-1], rates[-1])):
        ax.annotate(f"{rate:.2f}%", (games, rate), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=COLORS[2], weight="bold")
    ax.set(xlabel="시드당 완료한 학습 경기 수", ylabel="승률", ylim=(0, 100))
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", alpha=.2)


def action_chart(ax):
    groups = defaultdict(list)
    for row in rows("action_probabilities.csv"):
        key = tuple(int(row[name]) for name in ("turns_left", "round_margin", "pressure"))
        groups[key].append([float(row[action]) * 100 for action in ACTIONS])
    scenarios = [(1, -1, 0), (1, 1, 0), (1, -1, 2), (1, 1, 2)]
    averages = np.array([np.mean(groups[key], axis=0) for key in scenarios])
    x = np.arange(len(scenarios))
    for i, (label, color) in enumerate(zip(LABELS, COLORS)):
        ax.bar(x + (i - 1.5) * .19, averages[:, i], width=.18, label=label, color=color)
    ax.set_xticks(x, ["1점 뒤짐\n압박 0", "1점 앞섬\n압박 0", "1점 뒤짐\n압박 2", "1점 앞섬\n압박 2"])
    ax.set(ylabel="행동 선택 확률", ylim=(0, 100))
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.legend(ncol=2, loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=.2)


def scorecard(ax):
    replays = rows("replays.csv")
    first = next(row for row in replays if row["win_type"] == "decision")
    match = [row for row in replays if (row["seed"], row["match_seed"]) ==
             (first["seed"], first["match_seed"])]
    cards = ast.literal_eval(match[-1]["cards"])
    totals = tuple(map(sum, zip(*cards)))
    ax.set_axis_off()
    ax.set_title("대표 경기 점수판 · AI 판정승", loc="left", weight="bold", pad=10)
    ax.text(.02, .83, f"학습 시드 {first['seed']}  /  평가 경기 {first['match_seed']}  /  5분 × 3라운드",
            transform=ax.transAxes, color="#42526a")
    table = ax.table(cellText=[["AI", *(a for a, _ in cards), totals[0]],
                               ["고정 상대", *(b for _, b in cards), totals[1]]],
                     colLabels=["선수", "1라운드", "2라운드", "3라운드", "합계"],
                     cellLoc="center", bbox=(.02, .06, .96, .67))
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#233751" if row == 0 else "#eaf0f6")
        cell.set_text_props(color="white" if row == 0 else "#162b45",
                            weight="bold" if row == 0 or column == len(cards) + 1 else "normal")


def main():
    font_path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "NanumGothic:lang=ko"], text=True
    )
    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font_path).get_name(),
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    for filename, title, render in (
        ("learning_curve.png", "학습이 진행되면서 승률은 어떻게 바뀌었나", learning_chart),
        ("action_probabilities.png", "마지막 턴의 행동 선택 · 앞선 두 라운드 합계는 동점", action_chart),
    ):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        ax.set_title(title, loc="left", weight="bold", pad=12)
        render(ax)
        fig.savefig(OUTPUT / filename, dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 2.5), layout="constrained")
    scorecard(ax)
    fig.savefig(OUTPUT / "match_scorecard.png", dpi=180)
    plt.close(fig)

    final = [row for row in rows("evaluation.csv") if row["policy"] == "outcome_only"]
    games, wins, draws, losses = (sum(int(row[key]) for row in final)
                                for key in ("games", "wins", "draws", "losses"))
    fig = plt.figure(figsize=(13, 8), layout="constrained", facecolor="white")
    fig.suptitle("승패만 알려준 AI는 경기 상황에 따라 어떻게 움직일까?", fontsize=22, weight="bold")
    grid = fig.add_gridspec(3, 2, height_ratios=(.22, 1, 1.55))
    summary = fig.add_subplot(grid[0, :])
    summary.set_axis_off()
    summary.text(.5, .48, f"최종 승률  {wins / games:.2%}   |   {games:,}경기   ·   "
                 f"{wins:,}승  {draws:,}무  {losses:,}패",
                 ha="center", va="center", transform=summary.transAxes, fontsize=16, weight="bold",
                 color="#2457a6")
    scorecard(fig.add_subplot(grid[1, :]))
    learning = fig.add_subplot(grid[2, 0])
    learning.set_title("학습 10경기 단위 기록과 별도 평가", loc="left", weight="bold", pad=12)
    learning_chart(learning)
    actions = fig.add_subplot(grid[2, 1])
    actions.set_title("마지막 턴 선택 · 앞선 두 라운드 합계는 동점", loc="left", weight="bold", pad=12)
    action_chart(actions)
    fig.savefig(OUTPUT / "results_overview.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
