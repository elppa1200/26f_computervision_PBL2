"""카메라별 차선 설정 파일(JSON) 만들기 도구.

1) 영상에서 직접 찍기 (마우스 클릭)
    python -m anomaly.lane_tool draw 영상.mp4 cams/cam01.json [--frame 0]

    왼쪽 클릭  : 현재 차선에 점 추가
    오른쪽 클릭: 마지막 점 지우기
    n         : 현재 차선 끝내고 새 차선 시작
    t         : 현재 차선 실선/점선 바꾸기
    c         : 현재 차선 백색/황색 바꾸기
    d         : 현재 차선 통째로 지우기
    s         : 저장
    q / Esc   : 저장하고 종료

    차선은 차량 진행 방향을 따라 끝까지 길게 찍는 게 좋다 (점 10개 안팎이면 충분).
    도로 바깥 경계선(갓길선)도 찍어야 맨 바깥 차로의 위치를 계산할 수 있다.

2) AI Hub 클립의 차선 라벨을 설정 파일로 내보내기 (실험·확인용)
    python -m anomaly.lane_tool from-aihub CACHE_DIR 클립ID cams/aihub_clip.json

3) 설정 파일을 영상 위에 그려서 확인
    python -m anomaly.lane_tool show 영상.mp4 cams/cam01.json [--out 확인.jpg]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .online import save_lane_config

SOLID, DASHED = "실선", "점선"
WHITE, YELLOW = "백색", "황색"


def read_frame(video: str, index: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"영상을 읽을 수 없음: {video}")
    return frame


def draw_lines(img: np.ndarray, lines: list[dict], active: int | None = None) -> np.ndarray:
    """차선 목록을 이미지에 그린다. 실선=굵은 선, 점선=점선, 황색=노랑."""
    out = img.copy()
    for i, ln in enumerate(lines):
        pts = np.asarray(ln["points"], dtype=int)
        if len(pts) == 0:
            continue
        color = (0, 220, 255) if ln["color"] == YELLOW else (255, 255, 255)
        if i == active:
            color = (0, 255, 0)
        if ln["type"] == SOLID:
            cv2.polylines(out, [pts], False, color, 2, cv2.LINE_AA)
        else:
            for a, b in zip(pts[:-1], pts[1:]):
                n = max(1, int(np.hypot(*(b - a)) // 12))
                for k in range(0, n, 2):
                    p1 = a + (b - a) * k / n
                    p2 = a + (b - a) * min(k + 1, n) / n
                    cv2.line(out, tuple(p1.astype(int)), tuple(p2.astype(int)), color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(out, tuple(p), 3, color, -1)
        cv2.putText(out, f"{ln['line_id']}", tuple(pts[0] + [4, -4]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    return out


def cmd_draw(a) -> None:
    frame = read_frame(a.video, a.frame)
    h, w = frame.shape[:2]
    lines: list[dict] = []
    if Path(a.out).exists():                       # 이어서 편집
        cfg = json.loads(Path(a.out).read_text(encoding="utf-8"))
        lines = cfg["lines"]
        print(f"기존 설정 불러옴: 차선 {len(lines)}개")

    def new_line():
        nid = max([ln["line_id"] for ln in lines], default=0) + 1
        lines.append(dict(line_id=nid, type=DASHED, color=WHITE, points=[]))

    if not lines or lines[-1]["points"]:
        new_line()

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            lines[-1]["points"].append([int(x), int(y)])
        elif ev == cv2.EVENT_RBUTTONDOWN and lines[-1]["points"]:
            lines[-1]["points"].pop()

    def save():
        keep = [ln for ln in lines if len(ln["points"]) >= 2]
        save_lane_config(a.out, keep, w, h, camera=Path(a.video).stem)
        print(f"저장: {a.out} (차선 {len(keep)}개)")

    win = "차선 찍기  [n]새 차선 [t]실선/점선 [c]색 [d]지우기 [s]저장 [q]종료"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        cur = lines[-1]
        view = draw_lines(frame, lines, active=len(lines) - 1)
        cv2.putText(view, f"line {cur['line_id']}: {'SOLID' if cur['type'] == SOLID else 'DASHED'} "
                          f"{'YELLOW' if cur['color'] == YELLOW else 'WHITE'}  points={len(cur['points'])}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("n") and cur["points"]:
            new_line()
        elif k == ord("t"):
            cur["type"] = DASHED if cur["type"] == SOLID else SOLID
        elif k == ord("c"):
            cur["color"] = WHITE if cur["color"] == YELLOW else YELLOW
        elif k == ord("d"):
            cur["points"].clear()
        elif k == ord("s"):
            save()
        elif k in (ord("q"), 27):
            save()
            break
    cv2.destroyAllWindows()


def cmd_from_aihub(a) -> None:
    lanes = pd.read_parquet(Path(a.cache_dir) / "lanes.parquet")
    clips = pd.read_csv(Path(a.cache_dir) / "clips.csv")
    g = lanes[lanes.clip_id == a.clip_id]
    if g.empty:
        raise SystemExit(f"클립을 찾을 수 없음: {a.clip_id}")
    info = clips.set_index("clip_id").loc[a.clip_id]
    lines = [dict(line_id=int(lid), type=s.line_type.iloc[0], color=s.color.iloc[0],
                  points=s.sort_values("pt")[["x", "y"]].round(1).values.tolist())
             for lid, s in g.groupby("line_id")]
    save_lane_config(a.out, lines, int(info.width), int(info.height), camera=str(info.cctv_id))
    print(f"저장: {a.out} (차선 {len(lines)}개, 카메라 {info.cctv_id})")


def cmd_show(a) -> None:
    frame = read_frame(a.video, a.frame)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    h, w = frame.shape[:2]
    sx, sy = w / cfg["width"], h / cfg["height"]
    lines = [dict(ln, points=[[x * sx, y * sy] for x, y in ln["points"]]) for ln in cfg["lines"]]
    view = draw_lines(frame, lines)
    if a.out:
        cv2.imwrite(a.out, view)
        print(f"저장: {a.out}")
    else:
        cv2.imshow("차선 확인 (아무 키나 누르면 닫힘)", view)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description="카메라별 차선 설정 도구")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw", help="영상 위에 마우스로 차선 찍기")
    d.add_argument("video"); d.add_argument("out"); d.add_argument("--frame", type=int, default=0)
    f = sub.add_parser("from-aihub", help="AI Hub 클립 차선 라벨 → 설정 파일")
    f.add_argument("cache_dir"); f.add_argument("clip_id"); f.add_argument("out")
    s = sub.add_parser("show", help="설정 파일을 영상 위에 그려 확인")
    s.add_argument("video"); s.add_argument("config")
    s.add_argument("--frame", type=int, default=0); s.add_argument("--out", default=None)
    a = ap.parse_args()
    {"draw": cmd_draw, "from-aihub": cmd_from_aihub, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    main()
