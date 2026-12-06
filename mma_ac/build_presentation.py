"""Build the editable PowerPoint draft and embed the two presentation videos."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path("artifacts/outcome_experiment")
MEDIA = Path("presentation/승패보상_결과")
DEST = Path("presentation/강화학습_발표_초안.pptx")
NAVY = "12233A"
BLUE = "235A9F"
MUTED = "435873"
PALE = "EAF2FC"
WHITE = "FFFFFF"


def color(value):
    return RGBColor.from_string(value)


def text(slide, x, y, w, h, value, size=22, shade=NAVY, bold=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(0)
    for index, line in enumerate(value.split("\n")):
        paragraph = frame.paragraphs[0] if not index else frame.add_paragraph()
        paragraph.text = line
        paragraph.space_after = Pt(6)
        paragraph.font.name = "Noto Sans CJK KR"
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = color(shade)
    return box


def panel(slide, x, y, w, h):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(PALE)
    shape.line.fill.background()


def slide(prs, section, title, notes):
    page = prs.slides.add_slide(prs.slide_layouts[6])
    page.background.fill.solid()
    page.background.fill.fore_color.rgb = color(WHITE)
    text(page, .7, .42, 12, .32, section, 13, BLUE, True)
    text(page, .7, .88, 12, .85, title, 31, NAVY, True)
    text(page, .7, 7.04, 12, .28, f"강화학습 과제  /  {len(prs.slides):02d}", 11, MUTED)
    page.notes_slide.notes_text_frame.text = notes
    return page


def table(page, headers, rows, x, y, w, h, widths=None):
    grid = page.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h)).table
    if widths:
        for col, width in zip(grid.columns, widths):
            col.width = Inches(width)
    for i, values in enumerate((headers, *rows)):
        for j, value in enumerate(values):
            cell = grid.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color(NAVY if i == 0 else PALE if i % 2 else WHITE)
            cell.text = str(value)
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.font.name = "Noto Sans CJK KR"
            paragraph.font.size = Pt(17)
            paragraph.font.bold = i == 0
            paragraph.font.color.rgb = color(WHITE if i == 0 else NAVY)


def movie(page, name, poster, target_second):
    file = MEDIA / name
    reader = imageio_ffmpeg.read_frames(str(file))
    metadata = next(reader)
    try:
        frame = next(reader)
        for _ in range(round(metadata["fps"] * target_second)):
            frame = next(reader)
        Image.frombytes("RGB", metadata["size"], frame).save(poster)
    finally:
        reader.close()
    page.shapes.add_movie(str(file), Inches(.7), Inches(1.75), Inches(8.8), Inches(4.95),
                          poster_frame_image=str(poster), mime_type="video/mp4")


def main():
    with (ROOT / "method_comparison.csv").open() as f:
        comparisons = list(csv.DictReader(f))
    with (ROOT / "evaluation.csv").open() as f:
        finals = [row for row in csv.DictReader(f) if row["policy"] == "outcome_only"]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    p = slide(prs, "1. 문제 정의", "승패만 알려주면 AI는 어떻게 경기할까?",
              "0:00–0:25. 가상의 MMA 경기에서 승·무·패만 주고, 동일한 정책이 상황에 따라 무엇을 선택하는지 확인했습니다.")
    panel(p, .7, 1.9, 11.9, 2.0)
    text(p, 1.0, 2.23, 11.3, 1.3, "점수 차와 압박이 바뀌면\n득점, KO 시도, 리드 보호의 선택 확률도 바뀔까?", 30, NAVY, True)
    text(p, .75, 4.25, 11.7, 1.0, "가상 MMA 경기 · 5분씩 3라운드 · PyTorch Actor-Critic", 23, BLUE)
    text(p, .75, 6.2, 11.7, .4, "발표자  ____________________", 18, MUTED)

    p = slide(prs, "1. 문제 정의", "경기 환경과 상태·행동·보상",
              "0:25–1:10. 가상의 5분 3라운드입니다. 한 턴 100초로, 최대 9번 행동합니다. KO가 나면 즉시 끝나고, 끝까지 가면 라운드 채점 합계로 판정합니다.")
    table(p, ("항목", "실험 설정"), [
        ("Environment", "5분 × 3라운드. 한 턴 100초. KO 즉시 종료 또는 라운드 합계 판정"),
        ("State", "경기 진행도, 현재 라운드 점수 차, 완료 라운드 채점 차, 압박"),
        ("Action", "압박 쌓기, KO 시도, 득점 운영, 리드 보호"),
        ("Reward", "진행 중 0. 종료 시 승 +1 / 무 0 / 패 −1. KO승과 판정승은 +1"),
    ], .7, 1.8, 11.9, 3.8, [2.3, 9.6])
    text(p, .75, 6.05, 11.8, .55, "KO 성공 확률은 압박 0 / 1 / 2에서 각각 4% / 18% / 46%", 19, BLUE)

    p = slide(prs, "2. 적용 방법", "Actor-Critic으로 매 턴 학습",
              "1:10–1:55. Actor가 네 행동의 확률을 만들고 Critic은 상태의 가치를 예측합니다. 실제 보상과 다음 상태 가치를 합친 목표값으로 TD 오차를 구합니다.")
    text(p, .75, 1.82, 11.9, .7, "상태 → Actor가 행동 선택 → 환경의 결과 → Actor·Critic 업데이트", 24, BLUE, True)
    table(p, ("설정", "값"), [
        ("알고리즘", "1-step Actor-Critic. Actor와 Critic에 각각 은닉 유닛 64개"),
        ("최적화", "Adam, 학습률 0.0003, 할인율 0.99, 엔트로피 계수 0.06"),
        ("본 실험 학습량", "시드 11·31·51에서 각각 5,000경기. 총 15,000경기"),
        ("평가", "학습 250경기마다 별도 1,000경기. 학습 완료 후 별도 5,000경기"),
    ], .7, 2.65, 11.9, 3.35, [2.5, 9.4])
    text(p, .75, 6.22, 11.7, .45, "TD 오차 = 보상 + 할인된 다음 상태 가치 − 현재 상태 가치", 18, MUTED)

    p = slide(prs, "3. 결과", "학습이 진행되며 승률이 올랐다",
              "1:55–2:35. 초록은 탐색과 업데이트가 있는 실제 학습 경기, 파랑은 따로 치른 중간 평가입니다. 최종 5,000경기는 또 다른 평가입니다.")
    p.shapes.add_picture(str(ROOT / "learning_curve.png"), Inches(.7), Inches(1.8), width=Inches(8.15))
    wins, draws, losses = (sum(int(row[key]) for row in finals) for key in ("wins", "draws", "losses"))
    panel(p, 9.1, 2.0, 3.5, 3.5)
    text(p, 9.35, 2.22, 3.0, .45, "최종 평가 5,000경기", 18, NAVY, True)
    text(p, 9.35, 2.86, 3.0, .9, f"{wins / (wins + draws + losses):.2%}", 40, BLUE, True)
    text(p, 9.35, 3.86, 3.0, 1.2, f"{wins:,}승\n{draws:,}무 · {losses:,}패", 22)
    text(p, .75, 6.2, 11.7, .46, "중간 평가 승률  36.30% → 71.40% → 73.20%", 20, BLUE, True)

    p = slide(prs, "3. 결과", "같은 AI도 상황에 따라 선택을 바꿨다",
              "2:35–3:10. 앞선 두 라운드가 동점인 마지막 턴을 비교했습니다. 압박 0에서 앞설 때 리드 보호가 늘었고, 뒤진 상태에서 압박이 높으면 KO 시도가 늘었습니다.")
    p.shapes.add_picture(str(ROOT / "action_probabilities.png"), Inches(.7), Inches(1.8), width=Inches(8.2))
    text(p, 9.15, 2.2, 3.38, .6, "앞서면 리드 보호 증가", 19, NAVY, True)
    text(p, 9.15, 2.86, 3.38, .6, "4.88% → 21.35%", 23, BLUE, True)
    text(p, 9.15, 3.77, 3.38, .7, "뒤질 때도 압박이 높으면\nKO 시도 증가", 18, NAVY, True)
    text(p, 9.15, 4.72, 3.38, .6, "2.12% → 28.94%", 23, BLUE, True)
    text(p, .75, 6.2, 11.8, .5, "비교한 네 상황에서 가장 많이 선택한 행동은 득점 운영이었다.", 20, BLUE, True)

    with TemporaryDirectory() as directory:
        p = slide(prs, "3. 결과 동영상", "학습 진행과 5,000경기 승률",
                  "3:10–3:25. 발표 시간이 5분이라면 영상 전체 대신 학습 중 선택 변화와 최종 승률 장면을 짧게 소개합니다.")
        movie(p, "승패보상_발표영상.mp4", Path(directory) / "training.png", 15)
        text(p, 9.8, 2.1, 2.7, 2.5, "학습 10경기마다\n실제 행동 기록 갱신\n\n평가 10경기마다\n누적 승률 갱신", 20, NAVY, True)
        p = slide(prs, "3. 결과 동영상", "격투 경기처럼 보는 AI의 전술 선택",
                  "3:25–3:50. 경기 시간을 압축한 2D 재현입니다. 영상의 자세와 이동은 연출이고, 선택 행동과 점수는 평가 경기의 기록입니다.")
        movie(p, "경기중계_GUI.mp4", Path(directory) / "match.png", 1)
        text(p, 9.8, 2.07, 2.72, 2.5, "라운드 시계\n가상 득점\nAI가 선택한 행동\n종료 라운드 채점", 20, NAVY, True)
        text(p, 9.8, 5.55, 2.72, .75, "기록 기반 2D 재현", 17, MUTED)

        p = slide(prs, "3. 결과 분석", "알고리즘과 엔트로피 계수 비교",
                  "3:50–4:35. 본 실험과 동일하게 조건별 시드당 5,000경기를 학습하고, 동일한 경기 시드 5,000개로 평가했습니다. 알고리즘 비교는 엔트로피 0.06을 고정했습니다. 엔트로피 비교는 Actor-Critic을 고정했습니다.")
        results = []
        rates = []
        for method, coef, label in (("actor_critic", .06, "Actor-Critic"), ("reinforce", .06, "REINFORCE"),
                                    ("actor_critic", 0, "Actor-Critic")):
            rows = [row for row in comparisons if row["method"] == method and float(row["entropy"]) == coef]
            games = sum(int(row["eval_games"]) for row in rows)
            rate = sum(int(row["wins"]) for row in rows) / games
            per_seed = [int(row["wins"]) / int(row["eval_games"]) for row in rows]
            rates.append(rate)
            results.append((label, f"{coef:.2f}", f"{rate:.2%}", f"{min(per_seed):.1%}–{max(per_seed):.1%}"))
        table(p, ("알고리즘", "엔트로피 계수", "평균 승률", "시드별 범위"), results,
              .7, 1.85, 11.9, 2.38, [3.8, 2.4, 2.4, 3.3])
        method_delta = (rates[0] - rates[1]) * 100
        entropy_delta = (rates[2] - rates[0]) * 100
        text(p, .75, 4.65, 11.8, 1.08,
             f"Actor-Critic − REINFORCE (엔트로피 0.06)  {method_delta:+.2f}%p\n"
             f"엔트로피 0 − 0.06 (Actor-Critic)  {entropy_delta:+.2f}%p", 20, BLUE)
        text(p, .75, 6.15, 11.8, .55,
             "각 조건 시드당 학습 5,000경기 · 동일한 경기 시드에서 최종 평가 총 5,000경기", 16, MUTED)

        p = slide(prs, "4. 결론", "승패만으로도 상황별 선택을 배웠다",
                  "4:35–5:00. 이 가상 환경에서 학습한 정책은 득점을 주로 택하면서 상황에 따라 KO와 리드 보호 확률을 조정했습니다. 74.86%는 설정한 환경에서의 결과입니다.")
        panel(p, .7, 1.93, 11.9, 3.22)
        text(p, 1.0, 2.27, 11.2, 2.45, "득점 운영을 기본으로 선택했다.\n앞서면 리드 보호가, 압박이 높으면 KO 시도가 늘었다.\n별도 5,000경기 승률은 74.86%였다.", 26, NAVY, True)
        text(p, .75, 5.65, 11.7, .72, "결과는 이 가상 경기의 득점·KO 확률과 상대 규칙을 기준으로 해석한다.", 19, MUTED)

        p = slide(prs, "별첨. 프로그램 소스", "실행 코드와 원본 데이터",
                  "질의응답용입니다. 바탕화면 실행 폴더에서 소스와 원본 기록을 열 수 있습니다.")
        table(p, ("파일", "역할"), [
            ("tactical_match.py / agent.py", "가상 경기 환경과 Actor-Critic"),
            ("outcome_experiment.py", "시드별 학습, 10경기 단위 기록, 최종 평가"),
            ("outcome_comparison.py", "알고리즘 및 엔트로피 비교"),
            ("outcome_report.py / outcome_video.py", "그래프와 학습 과정 영상"),
            ("match_broadcast.py", "평가 경기 기록에 기반한 2D 중계 영상"),
        ], .7, 1.85, 11.9, 4.6, [5.5, 6.4])
        prs.save(DEST)


if __name__ == "__main__":
    main()
