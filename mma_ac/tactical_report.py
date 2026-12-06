"""Render the learning steps, measured changes, and a paired replay."""

import argparse
import csv
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from mma_ac.agent import ActorCritic
from mma_ac.tactical_match import play

LABELS = {
    "build_pressure": "압박 쌓기", "ko_attempt": "KO 시도",
    "score_points": "득점 운영", "protect_lead": "리드 보호",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-replay", action="store_true", help="Append the paired match replay")
    args = parser.parse_args()
    root = Path("artifacts/tactical_match")
    media = Path("presentation/media")
    media.mkdir(parents=True, exist_ok=True)
    with (root / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    with (root / "checkpoint_scorecards.csv").open() as file:
        scorecards = {(r["style"], int(r["step"])): r for r in csv.DictReader(file)}
    steps = sorted({int(r["step"]) for r in rows})
    if steps != list(range(0, 6001, 50)):
        raise ValueError("Expected recorded evaluations every 50 steps from 0 to 6,000")
    if set(scorecards) != {(style, step) for style in ("ko_first", "decision_first") for step in steps}:
        raise ValueError("Expected a recorded match scorecard for each style and step")
    rates, prepared, protected = {}, {}, {}
    for style in ("ko_first", "decision_first"):
        for step in steps:
            matching = [r for r in rows if r["style"] == style and int(r["step"]) == step]
            if len(matching) != 3:
                raise ValueError(f"Expected three training seeds for {style} at step {step}")
            rates[style, step] = sum(int(r["wins"]) for r in matching) / sum(
                int(r["games"]) for r in matching
            )
            attempts = sum(int(r["ko_attempts"]) for r in matching)
            prepared[style, step] = (
                sum(int(r["prepared_ko_attempts"]) for r in matching) / attempts
                if attempts else 0
            )
            protected[style, step] = sum(int(r["protect_with_lead"]) for r in matching)
    attack, stable = [ActorCritic.load(root / f"{style}_11.pt")
                      for style in ("ko_first", "decision_first")]
    for seed in range(30000, 31000):
        left, right = play(attack, seed), play(stable, seed)
        if (left[-1]["ko"] and left[-1]["prior_pressure"] == 2 and len(left) >= 4
                and right[-1]["result"] == 1 and not right[-1]["ko"]
                and any(t["action"] == "protect_lead" and t["prior_lead"] > 0 for t in right)
                and any(t["action"] == "score_points" and t["own_points"] for t in right)):
            break
    else:
        raise RuntimeError("No paired replay with prepared KO and protected decision win")
    with (root / "presentation_replay.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["style", "seed", *left[0]])
        writer.writeheader()
        for style, history in zip(("ko_first", "decision_first"), (left, right)):
            for info in history:
                writer.writerow({"style": style, "seed": seed, **info})

    font_path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "NanumGothic:lang=ko"], text=True
    )
    fonts = {size: ImageFont.truetype(font_path, size) for size in (22, 25, 29, 34, 42, 50)}
    output = media / "tactical-match-presentation.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(output), (1280, 720), fps=24, pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        codec="libx264", output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    red, blue, mint, gray = "#ffad88", "#8fd4ff", "#a1f1c7", "#c1cde0"

    def card():
        image = Image.new("RGB", (1280, 720), "#101b2e")
        draw = ImageDraw.Draw(image)

        def text(x, y, value, size=25, color="white"):
            draw.text((x, y), value, font=fonts[size], fill=color)

        return image, draw, text

    def hold(image, seconds):
        pixels = image.tobytes()
        for _ in range(round(seconds * 24)):
            writer.send(pixels)

    for step in steps:
        image, draw, text = card()
        text(48, 31, "학습 과정", 42)
        text(48, 91, f"학습 {step:,} / 6,000스텝   ·   50스텝마다 두 모델을 같은 조건에서 600경기씩 평가", 25, gray)
        for x, style, label, metric, value, color in (
            (48, "ko_first", "공격형", "KO 시도 중 압박을 최대치까지 쌓은 비율",
             f"{prepared['ko_first', step]:.1%}", red),
            (648, "decision_first", "안정형", "앞선 상태에서 리드 보호를 고른 횟수",
             f"{protected['decision_first', step]:,}회", blue),
        ):
            draw.rounded_rectangle((x, 150, x+584, 369), 18, fill="#1c2d47")
            text(x+24, 165, label, 34, color)
            text(x+24, 219, metric, 22, gray)
            text(x+24, 255, value, 34, color)
            text(x+285, 263, f"승률 {rates[style, step]:.2%}", 25)
            score = scorecards[style, step]
            result = ("상대 판정승", "무승부", "AI 판정승")[int(score["result"])+1]
            if score["ko"] == "True":
                result = "AI KO승"
            draw.rounded_rectangle((x+24, 312, x+560, 353), 8, fill="#101b2e")
            text(x+39, 320, f"AI {score['ai_total']} : {score['opponent_total']} 상대", 22, color)
            text(x+339, 320, result, 22)

        draw.rounded_rectangle((48, 384, 1232, 643), 18, fill="#1c2d47")
        text(73, 397, "전체 경기 승률", 25)
        draw.line((602, 414, 636, 414), fill=red, width=2)
        text(647, 400, "공격형 · KO 우선", 22, red)
        draw.line((875, 414, 909, 414), fill=blue, width=2)
        text(921, 400, "안정형 · 판정 우선", 22, blue)
        for percentage in (0, 50, 100):
            y = 596 - percentage * 1.5
            draw.line((145, y, 837, y), fill="#495d79", width=1)
            text(75, y-14, f"{percentage}%", 22, gray)
        for style, color in (("ko_first", red), ("decision_first", blue)):
            points = [(145 + 692*s/steps[-1], 596 - 150*rates[style, s])
                      for s in steps if s <= step]
            if len(points) > 1:
                draw.line(points, fill=color, width=2)
            x, y = points[-1]
            draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
        for tick in range(0, 6001, 1000):
            x = 145 + 692*tick/6000
            draw.line((x, 596, x, 602), fill=gray, width=1)
            text(x-22, 606, f"{tick:,}", 22, gray)
        if step == steps[-1]:
            draw.rounded_rectangle((862, 435, 1208, 629), 12, fill="#101b2e")
            text(883, 445, "최종 승률 확대  ·  68~78%", 22, gray)
            attack_rate = rates["ko_first", step]
            stable_rate = rates["decision_first", step]
            text(883, 477, f"{attack_rate:.2%}", 29, red)
            text(1064, 477, f"{stable_rate:.2%}", 29, blue)
            axis_left, axis_right, axis_y = 902, 1173, 539
            def position(rate):
                return axis_left + (axis_right-axis_left)*(rate-.68)/.10

            draw.line((axis_left, axis_y, axis_right, axis_y), fill="#546981", width=2)
            x_attack, x_stable = position(attack_rate), position(stable_rate)
            draw.line((x_attack, axis_y, x_stable, axis_y), fill=mint, width=4)
            for x, color in ((x_attack, red), (x_stable, blue)):
                draw.ellipse((x-7, axis_y-7, x+7, axis_y+7), fill=color)
            for tick in (.68, .73, .78):
                x = position(tick)
                draw.line((x, axis_y+6, x, axis_y+12), fill=gray, width=1)
                text(x-19, axis_y+15, f"{tick:.0%}", 22, gray)
            text(883, 587, f"안정형 +{100*(stable_rate-attack_rate):.2f}%p", 29, mint)
        text(48, 666, "점수판: 같은 시드로 치른 한 경기 · KO 때는 종료 전 채점 합계   |   그래프: 600경기 승률", 22, gray)
        if step == steps[-1]:
            image.save(media / "tactical-match-learning-curve.png")
        hold(image, 6 if step == steps[-1] else 4 if step == steps[0] else 1/3)

    for turn in range(11 if args.with_replay else 0):
        image, draw, text = card()
        text(48, 27, "경기 점수판 영상", 42)
        text(48, 90, f"6,000스텝 학습 모델  ·  동일한 경기 난수 시드 {seed}  ·  시연용 한 경기", 25, gray)
        for index, (style, label, history, color) in enumerate((
            ("ko_first", "공격형  ·  압박 → KO", left, red),
            ("decision_first", "안정형  ·  득점 → 보호", right, blue),
        )):
            x = 48 + index * 600
            draw.rounded_rectangle((x, 151, x+584, 610), 20, fill="#1c2d47")
            text(x+24, 174, label, 34, color)
            if turn == 0:
                text(x+24, 247, "1라운드 시작  ·  AI 0 : 0 상대", 29)
                text(x+24, 317, "압박을 쌓으면 KO 성공 확률이 올라감" if index == 0
                     else "득점으로 앞선 후 상대의 득점 기회를 줄임", 25)
                continue
            row = history[min(len(history), turn)-1]
            t = row["turn"]
            done = row["ko"] or t == 9
            cards = row["cards"]
            a, b = sum(a for a, _ in cards), sum(b for _, b in cards)
            text(x+24, 232, f"R{(t-1)//3+1} · 턴 {(t-1)%3+1}/3   |   채점 합계 {a} : {b}", 29)
            text(x+24, 282, f"선택  {LABELS[row['action']]}", 34, color)
            text(x+24, 338, f"이번 턴 득점   AI +{row['own_points']}   /   상대 +{row['opponent_points']}", 22, gray)
            if row["action"] == "build_pressure":
                note = f"압박 {row['prior_pressure']} → {row['pressure']}   ·   다음 KO 확률 {(4, 18, 46)[row['pressure']]}%"
            elif row["action"] == "ko_attempt":
                note = f"압박 {row['prior_pressure']}/2에서 시도   ·   성공 확률 {(4,18,46)[row['prior_pressure']]}%"
            elif row["action"] == "protect_lead":
                note = f"선택 전 점수 차 {row['prior_lead']:+d}   ·   상대 득점 확률 12%"
            else:
                note = "AI 득점 확률 72%   ·   상대 득점 확률 38%"
            text(x+24, 380, note, 25)
            card_labels = [f"R{i+1}  {p}:{q}" for i, (p, q) in enumerate(cards)]
            text(x+24, 439, "   /   ".join(card_labels) or "완료된 라운드 없음", 22, gray)
            if done:
                if row["result"] == 1:
                    winner = "공격형 AI" if style == "ko_first" else "안정형 AI"
                    result = f"{winner} 승 · {'KO' if row['ko'] else '판정'}"
                elif row["result"] == -1:
                    result = "상대 승 · 판정"
                else:
                    result = "무승부 · 판정"
                text(x+24, 501, result, 42, mint)
            if turn == 10:
                text(x+24, 565, f"전체 평가 승률   {rates[style, 0]:.2%} → {rates[style, 6000]:.2%}", 22, mint)
        text(48, 649, "각 AI는 같은 상대와 별도로 경기합니다. 전체 평가 승률은 시드 3개 × 200경기 기준입니다.", 22, gray)
        hold(image, 4 if turn in (0, 10) else 2)
    writer.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i",
                    str(output), "-f", "null", "-"], check=True)
    print(f"Replay seed {seed}: KO at turn {len(left)}, decision win at turn {len(right)}")


if __name__ == "__main__":
    main()
