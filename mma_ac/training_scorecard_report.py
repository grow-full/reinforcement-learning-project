"""Render every completed training game for a selected training seed."""

import argparse
import csv
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(11, 31, 51), default=11)
    parser.add_argument("--seconds", type=float, default=0.5, help="Time each scorecard is visible")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    with Path("artifacts/tactical_match/training_scorecards.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if int(r["seed"]) == args.seed]
    styles = ("ko_first", "decision_first")
    games = [[r for r in rows if r["style"] == style] for style in styles]
    if not all(games):
        raise ValueError("Training scorecards for both styles are required")
    for history in games:
        if [int(r["game"]) for r in history] != list(range(1, len(history)+1)):
            raise ValueError("Training game numbers must be consecutive")
    font_file = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "NanumGothic:lang=ko"], text=True
    )
    fonts = {s: ImageFont.truetype(font_file, s) for s in (20, 23, 28, 34, 44)}
    path = Path(f"presentation/media/tactical-training-scorecards-seed{args.seed}.mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = 12
    writer = imageio_ffmpeg.write_frames(
        str(path), (960, 540), fps=fps, pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        codec="libx264", output_params=["-movflags", "+faststart", "-preset", "fast"],
    )
    writer.send(None)
    for index in range(max(map(len, games))):
        image = Image.new("RGB", (960, 540), "#111d30")
        draw = ImageDraw.Draw(image)

        def text(x, y, value, size=23, color="white"):
            draw.text((x, y), value, fill=color, font=fonts[size])

        text(30, 24, "학습 경기별 점수판", 44)
        text(30, 88, f"학습 시드 {args.seed}  ·  경기 번호 순서  ·  완료된 모든 학습 경기", 23, "#b9c9df")
        for panel, history in enumerate(games):
            x = 30 + panel*456
            color = ("#ffac83", "#8fd7ff")[panel]
            name = ("공격형 AI", "안정형 AI")[panel]
            draw.rounded_rectangle((x, 137, x+444, 471), 18, fill="#1e2e47")
            text(x+19, 154, name, 34, color)
            if index >= len(history):
                text(x+19, 223, "완료된 학습 경기 기록 종료", 23, "#b9c9df")
                text(x+19, 278, f"총 {len(history):,}경기", 28)
                continue
            row = history[index]
            text(x+19, 213, f"경기 {row['game']}  /  종료 스텝 {int(row['step']):,}", 23)
            cards = [row[f"round_{round_number}"] or "—" for round_number in (1, 2, 3)]
            text(x+19, 265, "   /   ".join(f"R{i} {card}" for i, card in enumerate(cards, 1)), 20, "#b9c9df")
            text(x+19, 315, f"AI {row['ai_total']} : {row['opponent_total']} 상대", 34)
            outcome = ("상대 승 · 판정", "무승부 · 판정", f"{name} 승 · 판정")[int(row["result"])+1]
            if row["ko"] == "True":
                outcome = f"{name} 승 · KO"
            text(x+19, 394, outcome, 28, color)
        text(30, 495, "두 AI는 별도로 학습합니다. KO 때는 종료 전 채점 합계를 표시합니다.", 20, "#b9c9df")
        pixels = image.tobytes()
        for _ in range(max(1, round(args.seconds * fps))):
            writer.send(pixels)
    writer.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i",
                    str(path), "-f", "null", "-"], check=True)
    print(f"{path}: {len(games[0])} attack games, {len(games[1])} decision games")


if __name__ == "__main__":
    main()
