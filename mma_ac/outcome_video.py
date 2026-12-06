"""Render the outcome-only experiment and a representative match as an MP4."""

import ast
from collections import defaultdict
from itertools import accumulate
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from mma_ac.outcome_report import LABELS, rows
from mma_ac.tactical_match import ACTIONS

DESTINATION = Path("presentation/승패보상_결과/승패보상_발표영상.mp4")
SIZE = (1280, 720)
FPS = 24


def training_frames(font_path):
    batches = defaultdict(list)
    for row in rows("training_batches.csv"):
        batches[int(row["training_games"])].append(row)
    last_game = max(batches)
    if sorted(batches) != list(range(10, last_game + 1, 10)):
        raise ValueError("Expected a training record every 10 games")

    fonts = {size: ImageFont.truetype(font_path, size) for size in (22, 28, 36, 52)}
    base = Image.new("RGB", SIZE, "#101b2e")
    draw = ImageDraw.Draw(base)
    draw.text((48, 30), "승패 보상 AI의 실제 학습 과정", font=fonts[52], fill="white")
    draw.text((52, 108), "매 턴 모델 업데이트 · 시드마다 10경기를 마칠 때마다 그래프 갱신",
              font=fonts[28], fill="#b9cdea")
    draw.rounded_rectangle((50, 168, 1230, 302), radius=18, fill="#223552")
    draw.rounded_rectangle((50, 314, 1230, 444), radius=18, fill="#223552")
    draw.text((74, 328), "최근 10경기에서 고른 행동 · 시드 11", font=fonts[22], fill="#b9cdea")
    draw.rounded_rectangle((50, 456, 1230, 660), radius=18, fill="#223552")
    draw.text((74, 468), "학습 경기 누적 승률", font=fonts[28], fill="white")
    draw.text((54, 677), "점수판과 턴별 선택은 시드 11의 최근 한 경기 · 누적 승률은 시드 3개 합산",
              font=fonts[22], fill="#b9cdea")
    left, right, top, bottom = 136, 1177, 514, 600
    for fraction in (0, .5, 1):
        y = bottom - fraction * (bottom - top)
        draw.line((left, y, right, y), fill="#4b6380", width=1)
        draw.text((left - 10, y), f"{fraction:.0%}", font=fonts[22], fill="#b9cdea", anchor="rm")
    for index in range(6):
        x = left + (right - left) * index / 5
        draw.text((x, 609), f"{last_game * index // 5:,}", font=fonts[22], fill="#b9cdea", anchor="ma")

    wins = 0
    previous = None
    for completed, records in sorted(batches.items()):
        if len(records) != 3:
            raise ValueError(f"Expected three training batches at {completed} games")
        wins += sum(int(record["wins"]) for record in records)
        rate = wins / (completed * len(records))
        point = (left + (right - left) * completed / last_game, bottom - (bottom - top) * rate)
        if previous is not None:
            draw.line((previous, point), fill="#79caff", width=3)
        frame = base.copy()
        overlay = ImageDraw.Draw(frame)
        sample = next(record for record in records if record["seed"] == "11")
        cards = ast.literal_eval(sample["cards"])
        totals = [sum(card[side] for card in cards) for side in (0, 1)]
        result = "AI KO승" if sample["ko"] == "True" else {
            "1": "AI 판정승", "0": "무승부", "-1": "상대 판정승",
        }[sample["result"]]
        overlay.text((75, 185), f"시드당 {completed:,} / {last_game:,}경기",
                     font=fonts[36], fill="white")
        overlay.text((77, 246), f"누적 학습 스텝 {sum(int(record['step']) for record in records):,}",
                     font=fonts[28], fill="#b9cdea")
        overlay.text((1202, 190), f"AI {totals[0]} : {totals[1]} 상대",
                     font=fonts[36], fill="white", anchor="ra")
        overlay.text((1200, 250), result, font=fonts[28], fill="#b9cdea", anchor="ra")
        for index, (action, label) in enumerate(zip(ACTIONS, LABELS)):
            overlay.text((74 + index * 288, 361), f"{label}  {sample[action]}회",
                         font=fonts[28], fill="white")
        short_labels = dict(zip(ACTIONS, ("압박", "KO 시도", "득점", "리드 보호")))
        sequence = " → ".join(short_labels[action] for action in sample["match_actions"].split())
        overlay.text((74, 404), f"마지막 경기 턴 순서   {sequence}", font=fonts[22], fill="#a1f1c7")
        overlay.text((1202, 466), f"{rate:.2%}", font=fonts[36], fill="#79caff", anchor="ra")
        x, y = point
        overlay.ellipse((x - 5, y - 5, x + 5, y + 5), fill="white")
        previous = point
        hold_seconds = 3 if completed == last_game else 1 / FPS
        if completed < last_game and (completed == 10 or completed % 500 == 0):
            hold_seconds = 1.5
        yield frame, hold_seconds


def final_evaluation_frames(font_path):
    games = sorted(rows("final_games.csv"), key=lambda row: int(row["match_seed"]))
    count = len(games)
    if count != 5000 or len({row["match_seed"] for row in games}) != count:
        raise ValueError("Expected 5,000 distinct final evaluation games")
    wins = list(accumulate(row["result"] == "1" for row in games))
    fonts = {size: ImageFont.truetype(font_path, size) for size in (22, 30, 50)}
    base = Image.new("RGB", SIZE, "#101b2e")
    draw = ImageDraw.Draw(base)
    draw.text((52, 35), "5,000경기", font=fonts[50], fill="white")
    draw.text((55, 104), "학습이 끝난 모델의 누적 승률 · 10경기마다 갱신",
              font=fonts[30], fill="#b9cdea")
    draw.rounded_rectangle((50, 174, 1230, 666), radius=18, fill="#223552")
    left, right, top, bottom = 140, 1170, 283, 595
    for fraction in (0, .25, .5, .75, 1):
        y = bottom - fraction * (bottom - top)
        draw.line((left, y, right, y), fill="#4b6380", width=1)
        draw.text((left - 12, y), f"{fraction:.0%}", font=fonts[22], fill="#b9cdea", anchor="rm")
    for index in range(6):
        x = left + (right - left) * index / 5
        draw.text((x, 618), f"{count * index // 5:,}", font=fonts[22], fill="#b9cdea", anchor="ma")

    previous = None
    for played in range(10, count + 1, 10):
        rate = wins[played - 1] / played
        point = (left + (right - left) * played / count, bottom - (bottom - top) * rate)
        if previous is not None:
            draw.line((previous, point), fill="#79caff", width=3)
        frame = base.copy()
        overlay = ImageDraw.Draw(frame)
        overlay.text((74, 200), f"{played:,} / {count:,}경기", font=fonts[30], fill="white")
        overlay.text((1202, 193), f"{rate:.2%}", font=fonts[50], fill="#79caff", anchor="ra")
        x, y = point
        overlay.ellipse((x - 5, y - 5, x + 5, y + 5), fill="white")
        previous = point
        yield frame, 4 if played == count else 1 / FPS


def main():
    font_path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "NanumGothic:lang=ko"], text=True
    )
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(DESTINATION), SIZE, fps=FPS, codec="libx264", pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart"],
    )
    writer.send(None)

    def hold(frame, seconds):
        pixels = frame.tobytes()
        for _ in range(round(seconds * FPS)):
            writer.send(pixels)

    try:
        for frame, seconds in training_frames(font_path):
            hold(frame, seconds)
        for frame, seconds in final_evaluation_frames(font_path):
            hold(frame, seconds)
    finally:
        writer.close()


if __name__ == "__main__":
    main()
