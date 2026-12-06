"""Render the full-match learning curve and paired replay."""

import csv
from pathlib import Path
import subprocess
from statistics import mean

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageDraw, ImageFont

from mma_ac.agent import ActorCritic
from mma_ac.full_match_experiment import rollout


def main():
    root = Path("artifacts/full_match")
    media = Path("presentation/media")
    media.mkdir(parents=True, exist_ok=True)
    font_file = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "NanumGothic:lang=ko"], text=True
    )
    with (root / "learning_curve.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 39
    steps = sorted({int(r["step"]) for r in rows})
    curve = [100 * mean(float(r["win_rate"]) for r in rows if int(r["step"]) == s) for s in steps]
    plot_font = FontProperties(fname=font_file)
    fig, ax = plt.subplots(figsize=(10, 5.625), layout="constrained")
    for seed in ("11", "31", "51"):
        ax.plot(steps, [100 * float(r["win_rate"]) for r in rows if r["seed"] == seed],
                color="#a8bacc", alpha=.75)
    ax.plot(steps, curve, "o-", color="#1767a0", linewidth=3)
    ax.set(title="", ylim=(0, 105))
    ax.set_title("고정 상대와 치른 전체 경기의 학습 곡선", fontproperties=plot_font, fontsize=22)
    ax.set_xlabel("학습 스텝", fontproperties=plot_font, fontsize=13)
    ax.set_ylabel("승률 (%)", fontproperties=plot_font, fontsize=13)
    ax.grid(alpha=.2)
    fig.savefig(media / "full-match-learning-curve.png", dpi=160)
    plt.close(fig)

    agents = [ActorCritic.load(root / f"{name}_11.pt") for name in ("before", "after")]
    for seed in range(30000, 30200):
        games = [rollout(agent, seed, sampling=True) for agent in agents]
        if (games[0][-1]["reward"] < 0 and games[1][-1]["ko"]
                and 3 < games[1][-1]["turn"] <= 6):
            break
    else:
        raise RuntimeError("No paired loss-to-second-round-KO replay found")
    with (root / "demo_replay.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["phase", "seed", *games[0][0]])
        writer.writeheader()
        for phase, game in zip(("before", "after"), games):
            for row in game:
                writer.writerow({"phase": phase, "seed": seed, **row})

    output = media / "full-match-before-after.mp4"
    writer = imageio_ffmpeg.write_frames(str(output), (1280, 720), fps=24,
                                         pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                                         codec="libx264", output_params=["-movflags", "+faststart"])
    writer.send(None)
    fonts = {s: ImageFont.truetype(font_file, s) for s in (22, 25, 30, 36, 44)}
    red, blue, mint, pale = "#ffa484", "#82ceff", "#87efbf", "#adbed4"
    for turn in range(10):
        im = Image.new("RGB", (1280, 720), "#0f1b2d")
        d = ImageDraw.Draw(im)
        def text(x, y, value, size=25, fill="white"):
            d.text((x, y), value, fill=fill, font=fonts[size])

        text(46, 30, "같은 상대에게 다시 도전하면 어떤 차이가 날까?", 44)
        text(46, 95, f"학습 전후 비교  ·  같은 상대·난수 시드 {seed}  ·  1라운드부터 시작", 25, pale)
        for i, (label, history) in enumerate(zip(("학습 전 AI", "6,000스텝 학습 후 AI"), games)):
            x = 46 + i * 602
            d.rounded_rectangle((x, 148, x+586, 594), 20, fill="#1c2c44")
            text(x+23, 167, label, 36, red if i == 0 else blue)
            row = history[min(turn,len(history))-1] if turn else None
            played_turns = history[:turn]
            agent_total = sum(h["agent_points"] for h in played_turns)
            opponent_total = sum(h["opponent_points"] for h in played_turns)
            d.rounded_rectangle((x+23, 222, x+562, 290), 12, fill="#0f1b2d")
            text(x+41, 238, f"AI   {agent_total:02d}", 30, blue)
            text(x+378, 238, f"상대   {opponent_total:02d}", 30, red)
            text(x+231, 241, "누적 점수", 25, pale)
            if row:
                taken = "KO 시도" if row["action"] == 0 else "판정 운영"
                text(x+23, 304, f"R{row['round']} · 턴 {(row['turn']-1)%3+1}/3   |   {taken}", 25)
                text(x+23, 339, f"KO 시도 {row['ko_probability']:.1%}   /   판정 운영 {1-row['ko_probability']:.1%}", 22, pale)
                p = row["ko_probability"]
                d.rounded_rectangle((x+23, 383, x+550, 403), 8, fill=blue)
                d.rounded_rectangle((x+23, 383, x+23+527*p, 403), 8, fill=red)
                if turn <= len(history) and not row["ko"]:
                    text(x+23, 413, f"이번 턴 득점   AI +{row['agent_points']}   /   상대 +{row['opponent_points']}", 22, mint)
                rounds = []
                for round_index in (1, 2, 3):
                    played = [h for h in history[:turn] if h["round"] == round_index]
                    a = sum(h["agent_points"] for h in played)
                    b = sum(h["opponent_points"] for h in played)
                    rounds.append(f"R{round_index}  {a}:{b}" if played else f"R{round_index}  —")
                text(x+23, 458, "   /   ".join(rounds), 25)
                if row["done"]:
                    result = "KO승 · 즉시 종료" if row["ko"] else ("판정패", "무승부", "판정승")[row["reward"]+1]
                    text(x+23, 515, result, 36, mint if row["reward"] == 1 else red)
            else:
                text(x+23, 322, "1라운드 시작", 30)
                text(x+23, 372, "AI와 고정 상대가 각 턴을 진행", 25, pale)
        text(46, 625, f"평가 200경기 × 3시드  ·  평균 승률 {curve[0]:.1f}% → {curve[-1]:.1f}%", 25, mint)
        text(46, 665, "영상은 학습 전 패배와 학습 후 2라운드 KO승이 나온 한 경기 예시입니다.", 22, pale)
        frames = 96 if turn == 9 else 48
        pixels = im.tobytes()
        for _ in range(frames):
            writer.send(pixels)
    writer.close()
    print(f"Mean evaluation win rate: {curve[0]:.2f}% -> {curve[-1]:.2f}%; replay seed={seed}")


if __name__ == "__main__":
    main()
