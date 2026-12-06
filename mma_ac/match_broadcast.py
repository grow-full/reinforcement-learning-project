"""Render a broadcast-style 2D reconstruction of a recorded evaluation match."""

import ast
import math
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from mma_ac.outcome_report import LABELS, rows
from mma_ac.tactical_match import ACTIONS, ROUND_SECONDS, SECONDS_PER_TURN

MEDIA = Path("presentation/승패보상_결과")
ASSETS = Path("presentation/경기중계_소스")
SIZE = (1280, 720)
FPS = 24
HOLD = 2.6
BLUE = "#77c7ff"
RED = "#ff9c88"


def cutouts():
    atlas = Image.open(ASSETS / "athlete_atlas.png").convert("RGB")
    pixels = np.asarray(atlas).astype(np.int16)
    green = pixels[:, :, 1] - np.maximum(pixels[:, :, 0], pixels[:, :, 2])
    alpha = np.clip((52 - green) * 6, 0, 255).astype(np.uint8)
    sprite = atlas.convert("RGBA")
    sprite.putalpha(Image.fromarray(alpha))
    # Separate the silhouettes with an angled boundary next to the extended glove.
    regions = [
        [(0, 0), (328, 0), (328, 1024), (0, 1024)],
        [(328, 0), (860, 0), (860, 210), (827, 250), (780, 505), (780, 1024), (328, 1024)],
        [(860, 0), (1150, 0), (1150, 1024), (780, 1024), (780, 505), (827, 250), (860, 210)],
        [(1150, 0), (1536, 0), (1536, 1024), (1150, 1024)],
    ]
    fighters = [[], []]
    for region in regions:
        mask = Image.new("L", atlas.size)
        ImageDraw.Draw(mask).polygon(region, fill=255)
        masked = sprite.copy()
        masked.putalpha(Image.fromarray(np.where(np.asarray(mask), alpha, 0).astype(np.uint8)))
        box = masked.getbbox()
        art = masked.crop(box)
        for side, tint in enumerate(((.68, 1.02, 1.52), (1.58, .78, .72))):
            data = np.array(art)
            rgb = data[..., :3].astype(float)
            band = np.arange(art.height)[:, None] / art.height
            dark_fabric = (band > .37) & (band < .65) & (rgb.max(axis=2) < 120)
            rgb[dark_fabric] *= tint
            data[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
            picture = Image.fromarray(data)
            picture = picture.resize((round(355 * art.width / art.height), 355), Image.Resampling.LANCZOS)
            fighters[side].append(ImageOps.mirror(picture) if side else picture)
    return fighters


def timecode(seconds):
    return f"{seconds // 60}:{seconds % 60:02d}"


def render_frames(arena, fighters, fonts, match):
    names = dict(zip(ACTIONS, LABELS))
    score = [0, 0]
    cards = ()
    for index, row in enumerate(match):
        action = row["action"]
        points = (int(row["own_points"]), int(row["opponent_points"]))
        end_time = ROUND_SECONDS - int(row["round_elapsed_seconds"])
        next_cards = ast.literal_eval(row["cards"])
        frames = round(FPS * HOLD)
        for frame in range(frames):
            progress = frame / (frames - 1)
            beat = math.sin(math.pi * progress) ** 2
            breath = math.sin(progress * math.tau * 2)
            exchange = .36 < progress < .72
            own_pose = {"score_points": 1, "ko_attempt": 1, "protect_lead": 2,
                        "build_pressure": 3}[action] if exchange else (3 if .18 < progress < .36 else 0)
            other_pose = (1 if points[1] else 2) if exchange else 0
            closing = {"build_pressure": 65, "score_points": 69,
                       "protect_lead": -49, "ko_attempt": 82}[action]
            positions = (507 + closing * beat, 782 - 33 * beat)
            image = arena.copy()
            surface = ImageDraw.Draw(image)
            for x in positions:
                surface.ellipse((x - 67, 559, x + 60, 592), fill=(42, 44, 51))
            for side, (x, pose) in enumerate(zip(positions, (own_pose, other_pose))):
                art = fighters[side][pose]
                image.paste(art, (round(x - art.width / 2), round(578 - art.height + 3 * breath)),
                            art)
            view = ImageDraw.Draw(image)

            def label(x, y, content, size=25, fill="white", anchor=None):
                view.text((x, y), content, font=fonts[size], fill=fill, anchor=anchor)

            shown_score = [score[side] + (points[side] if progress >= .66 else 0)
                           for side in (0, 1)]
            view.rounded_rectangle((34, 28, 1246, 120), radius=15, fill="#101b2e")
            view.rectangle((34, 43, 40, 106), fill=BLUE)
            view.rectangle((1240, 43, 1246, 106), fill=RED)
            label(58, 49, "AI", 36, BLUE)
            label(1220, 49, "고정 상대", 36, RED, "ra")
            label(443, 52, str(shown_score[0]), 36, BLUE, "ma")
            label(837, 52, str(shown_score[1]), 36, RED, "ma")
            match_time = end_time + round(SECONDS_PER_TURN * (1 - progress))
            label(640, 40, f"{row['round']}라운드", 22, "#c7d5e8", "ma")
            label(640, 72, timecode(match_time), 36, "white", "ma")
            label(640, 138, "현재 라운드 가상 득점", 18, "#e2eafb", "ma")
            view.rounded_rectangle((34, 609, 1246, 696), radius=15, fill="#101b2e")
            label(58, 628, f"AI 선택  {names[action]}", 32, BLUE)
            label(1222, 625, f"행동 {row['turn']} / {len(match)}  ·  행동 전 압박 {row['prior_pressure']}",
                  22, "#e2eafb", "ra")
            display_cards = next_cards if progress >= .85 else cards
            scores = "  /  ".join(f"{a}–{b}" for a, b in display_cards) or "채점 전"
            label(1222, 663, f"완료 라운드  {scores}", 18, "#e2eafb", "ra")
            label(58, 668, "학습 모델 기록을 바탕으로 한 2D 재현 · 경기 시간 압축", 18, "#e2eafb")
            yield image

        score = [score[side] + points[side] for side in (0, 1)] if end_time else [0, 0]
        cards = next_cards

    totals = tuple(map(sum, zip(*cards)))
    view.rounded_rectangle((380, 293, 900, 430), radius=20, fill="#101b2e")
    label(640, 316, f"AI 판정승  {totals[0]}–{totals[1]}", 48, BLUE, "ma")
    label(640, 378, "  /  ".join(f"{a}–{b}" for a, b in cards), 25, "white", "ma")
    for _ in range(FPS * 3):
        yield image


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    source = rows("replays.csv")
    match = [row for row in source if row["seed"] == "31" and row["win_type"] == "decision"]
    if not match:
        raise ValueError("Missing the seed 31 decision replay")
    font = subprocess.check_output(["fc-match", "-f", "%{file}", "NanumGothic:lang=ko"], text=True)
    fonts = {size: ImageFont.truetype(font, size) for size in (18, 22, 25, 32, 36, 48)}
    arena = ImageOps.fit(Image.open(ASSETS / "arena.png").convert("RGB"), SIZE)
    writer = imageio_ffmpeg.write_frames(
        str(MEDIA / "경기중계_GUI.mp4"), SIZE, fps=FPS, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for frame in render_frames(arena, cutouts(), fonts, match):
            writer.send(frame.tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    main()
