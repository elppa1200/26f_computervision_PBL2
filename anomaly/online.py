"""실시간(프레임 단위) 이상주행 판정기.

식별 시스템(detect_system.py)처럼 영상을 한 프레임씩 처리하는 코드에 끼워 쓰는 부품이다.
매 프레임 추적 결과(차량 번호 + 박스)를 넣으면, 그 프레임에 새로 생긴 이상주행 이벤트를 돌려준다.

    from anomaly.online import AnomalyDetector, load_lane_config
    det = AnomalyDetector(load_lane_config("cams/cam01.json", frame_w, frame_h), fps=30)
    for frame_idx, boxes in ...:                    # boxes: [(track_id, x1, y1, x2, y2), ...]
        for ev in det.update(frame_idx, boxes):
            print(ev["type"], ev["track_id"], ev["x"], ev["y"])

이벤트 종류
- lane_change       : 차선을 넘음 (겹선은 1회로 합침)
- solid_cross       : 넘은 선이 실선
- multi_lane_change : multi_window_s 초 안에 2회 이상 차로변경 (연속 차로변경)
- straddle          : 차선을 넘지 않고 straddle_s 초 이상 선 위에 머무름 (실험용)
- swerve / hard_brake / stop : 급회피 / 급감속 / 정지 (motion.py)

판정 원리는 lane_geometry.py 와 같다(차선 기준 부호 있는 거리 + 히스테리시스 + 겹선 합침).
차이는 '미래 프레임을 볼 수 없다'는 점이라, 흔들림 제거를 뒤쪽 창 중앙값으로 하고,
같은 선을 짧은 시간 안에 되돌아 넘는 '깜빡임'은 flicker_s 초 기다렸다가 확정한다.
"""

from __future__ import annotations

import json
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .lane_geometry import ClipLanes, LaneParams, anchor_points
from .motion import MOTION_TYPES, MotionDetector, MotionParams

EVENT_TYPES = ("lane_change", "solid_cross", "multi_lane_change", "straddle") + MOTION_TYPES
# 위험 지점 누적에 기본으로 쓰는 이벤트 (straddle 은 정상 차로변경과 구분이 안 돼서 제외)
DEFAULT_REPORT = ("lane_change", "solid_cross", "multi_lane_change") + MOTION_TYPES


@dataclass
class OnlineParams:
    lane: LaneParams = field(default_factory=LaneParams)
    smooth_s: float = 0.3           # 흔들림 제거 창 (초). AI Hub 10fps 에서 3프레임
    flicker_s: float = 0.8          # 이 시간 안에 같은 선을 되돌아 넘으면 둘 다 무시
    multi_window_s: float = 4.0     # 연속 차로변경 판정 시간 (an5 두 넘음 간격 최대 3.5초)
    straddle_s: float = 2.0         # 차선 물기(실험용) 판정 시간
    max_age_s: float = 1.0          # 이 시간 동안 안 보인 차량은 기록 삭제
    min_lane_w_obs: int = 3         # 차로폭을 믿기 위한 최소 관측 수 (그 전엔 박스 폭×2)


# ---------------------------------------------------------------------------
# 카메라별 차선 설정
# ---------------------------------------------------------------------------
def load_lane_config(path: str | Path, frame_w: int | None = None, frame_h: int | None = None) -> ClipLanes:
    """차선 설정 JSON → ClipLanes. 영상 해상도가 설정과 다르면 좌표를 비율대로 맞춘다.

    JSON 형식:
    {"camera": "cam01", "width": 1280, "height": 720,
     "lines": [{"line_id": 1, "type": "실선", "color": "백색", "points": [[x, y], ...]}, ...]}
    """
    return lanes_from_config(json.loads(Path(path).read_text(encoding="utf-8")), frame_w, frame_h)


def lanes_from_config(cfg: dict, frame_w: int | None = None, frame_h: int | None = None) -> ClipLanes:
    """차선 설정(dict) → ClipLanes. 형식은 load_lane_config 와 같다."""
    sx = (frame_w / cfg["width"]) if frame_w and cfg.get("width") else 1.0
    sy = (frame_h / cfg["height"]) if frame_h and cfg.get("height") else 1.0
    rows = []
    for ln in cfg["lines"]:
        for k, (x, y) in enumerate(ln["points"]):
            rows.append(dict(line_id=int(ln["line_id"]), line_type=ln.get("type", "점선"),
                             color=ln.get("color", "백색"), pt=k, x=x * sx, y=y * sy))
    return ClipLanes(pd.DataFrame(rows, columns=["line_id", "line_type", "color", "pt", "x", "y"]))


def save_lane_config(path: str | Path, lines: list[dict], width: int, height: int, camera: str = "") -> None:
    """차선 목록 → 설정 JSON 저장. lines: [{"line_id", "type", "color", "points": [[x, y], ...]}]"""
    cfg = dict(camera=camera, width=int(width), height=int(height), lines=lines)
    Path(path).write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# 차량별 상태
# ---------------------------------------------------------------------------
class _TrackState:
    def __init__(self, n_lines: int, smooth_n: int):
        self.sd_hist: deque = deque(maxlen=smooth_n)   # 최근 부호 있는 거리 (흔들림 제거용)
        self.state = np.zeros(n_lines, dtype=int)       # 선별 확정된 쪽 (−1 왼쪽, +1 오른쪽, 0 모름)
        self.prev_sign = np.zeros(n_lines, dtype=int)
        self.sign_frame = np.zeros(n_lines, dtype=int)  # 부호가 마지막으로 바뀐 프레임
        self.lane_ws: deque = deque(maxlen=60)          # 관측된 차로폭
        self.pending: list[dict] = []                   # 깜빡임 확인 대기 중인 넘음
        self.changes: list[int] = []                    # 확정된 차로변경 프레임
        self.last_change: dict | None = None            # 겹선 합침용 직전 차로변경
        self.on_line_since: int | None = None
        self.straddle_reported = False
        self.crossed_in_run = False
        self.last_seen = 0


class AnomalyDetector:
    """프레임 단위 이상주행 판정기. 카메라(차선 설정) 1개당 1개 만든다."""

    def __init__(self, lanes: ClipLanes, fps: float, params: OnlineParams | None = None,
                 motion: MotionParams | None = None, use_motion: bool = True,
                 frame_wh: tuple[int, int] | None = None):
        self.lanes = lanes
        self.fps = float(fps)
        self.p = params or OnlineParams()
        self.tracks: dict[int, _TrackState] = {}
        # 급회피·급감속·정지 판정 (motion.py). 차선 설정이 없어도 동작한다
        self.motion = MotionDetector(lanes, fps, motion, frame_wh=frame_wh) if use_motion else None
        self._smooth_n = max(1, round(self.p.smooth_s * self.fps))
        self._flicker_f = self.p.flicker_s * self.fps
        self._multi_f = self.p.multi_window_s * self.fps
        self._straddle_f = self.p.straddle_s * self.fps
        self._max_age_f = self.p.max_age_s * self.fps

    # -- 공개 함수 ----------------------------------------------------------
    def update(self, frame: int, boxes) -> list[dict]:
        """한 프레임 처리. boxes: [(track_id, x1, y1, x2, y2), ...] → 새 이벤트 목록."""
        events: list[dict] = []
        boxes = list(boxes)
        if self.motion is not None:
            events += self.motion.update(frame, boxes)
        if len(self.lanes) == 0:
            return events
        if boxes:
            arr = np.asarray([b[1:5] for b in boxes], dtype=float)
            df = pd.DataFrame(arr, columns=["x1", "y1", "x2", "y2"])
            P = anchor_points(df, self.p.lane)
            SD = self.lanes.signed_distance(P, self.p.lane.extend_px)
            for (tid, *_), pt, sd, (x1, _, x2, _) in zip(boxes, P, SD, arr):
                events += self._update_track(int(tid), frame, pt, sd, x2 - x1)
        # 오래 안 보인 차량: 대기 중인 넘음은 확정하고 기록 삭제
        for tid in [t for t, s in self.tracks.items() if frame - s.last_seen > self._max_age_f]:
            events += self._flush(tid, self.tracks[tid], frame, force=True)
            del self.tracks[tid]
        return events

    def finish(self, frame: int) -> list[dict]:
        """영상 끝: 대기 중인 이벤트를 모두 확정해서 돌려준다."""
        events = []
        for tid, s in list(self.tracks.items()):
            events += self._flush(tid, s, frame, force=True)
        self.tracks.clear()
        return events

    # -- 내부 -------------------------------------------------------------
    def _lane_w(self, s: _TrackState, box_w: float) -> float:
        if len(s.lane_ws) >= self.p.min_lane_w_obs:
            return float(np.median(s.lane_ws))
        return 2.0 * box_w

    def _update_track(self, tid: int, frame: int, pt, sd_raw: np.ndarray, box_w: float) -> list[dict]:
        p, lanes = self.p, self.lanes
        s = self.tracks.get(tid)
        if s is None:
            s = self.tracks[tid] = _TrackState(len(lanes), self._smooth_n)
        s.last_seen = frame
        s.sd_hist.append(sd_raw)
        with warnings.catch_warnings():   # 차선 범위 밖(전부 NaN)인 선은 경고 없이 NaN 유지
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanmedian(np.vstack(s.sd_hist), axis=0) if len(s.sd_hist) > 1 else sd_raw

        # 차로폭 관측 (좌우 차선이 모두 보일 때)
        pos = np.where(sd > 0, sd, np.inf)
        neg = np.where(sd < 0, -sd, np.inf)
        dl, dr = pos.min(initial=np.inf), neg.min(initial=np.inf)
        if np.isfinite(dl) and np.isfinite(dr):
            s.lane_ws.append(dl + dr)
        w = self._lane_w(s, box_w)
        margin = p.lane.hysteresis * w

        # 선별 넘음 검사
        for j in range(len(lanes)):
            v = sd[j]
            if not np.isfinite(v):
                continue
            sg = 1 if v > 0 else -1
            if sg != s.prev_sign[j]:
                s.sign_frame[j] = frame
                s.prev_sign[j] = sg
            if abs(v) <= margin:
                continue
            if s.state[j] != 0 and sg != s.state[j]:
                self._add_crossing(s, j, int(s.sign_frame[j]), sg, pt, sd, w)
            s.state[j] = sg

        events = self._flush(tid, s, frame)

        # 차선 물기 (실험용): 선 위에 오래 머무르는데 넘지는 않음
        near = min(dl, dr)
        on_line = np.isfinite(near) and near / w < p.lane.straddle
        if on_line:
            if s.on_line_since is None:
                s.on_line_since, s.straddle_reported, s.crossed_in_run = frame, False, False
            if (not s.straddle_reported and not s.crossed_in_run and not s.pending
                    and frame - s.on_line_since >= self._straddle_f):
                s.straddle_reported = True
                events.append(self._event("straddle", tid, frame, pt))
        else:
            s.on_line_since = None
        return events

    def _add_crossing(self, s: _TrackState, j: int, frame: int, sg: int, pt, sd, w) -> None:
        lanes = self.lanes
        # 깜빡임: 같은 선을 반대 방향으로 방금 넘은 대기 건이 있으면 둘 다 취소
        for k, c in enumerate(s.pending):
            if c["j"] == j and c["sign"] != sg and frame - c["frame"] <= self._flicker_f:
                del s.pending[k]
                return
        s.crossed_in_run = True
        s.pending.append(dict(j=j, frame=frame, sign=sg, x=float(pt[0]), y=float(pt[1]),
                              sd=np.array(sd), w=w))

    def _flush(self, tid: int, s: _TrackState, now: int, force: bool = False) -> list[dict]:
        """깜빡임 대기 시간이 지난 넘음을 확정해서 이벤트로 만든다."""
        events = []
        keep = []
        for c in sorted(s.pending, key=lambda c: c["frame"]):
            if not force and now - c["frame"] < self._flicker_f:
                keep.append(c)
                continue
            events += self._confirm(tid, s, c)
        s.pending = keep
        return events

    def _confirm(self, tid: int, s: _TrackState, c: dict) -> list[dict]:
        lanes, p = self.lanes, self.p
        j = c["j"]
        solid, yellow = bool(lanes.is_solid[j]), bool(lanes.is_yellow[j])
        direction = "L2R" if c["sign"] > 0 else "R2L"
        extra = dict(line_id=int(lanes.line_ids[j]), direction=direction, solid=solid, yellow=yellow)
        prev = s.last_change
        # 겹선: 직전 차로변경과 같은 방향이고 두 선 간격이 좁으면 같은 차로변경
        if prev is not None and prev["direction"] == direction:
            a, b = c["sd"][j], c["sd"][prev["j"]]
            if np.isfinite(b) and abs(a - b) < p.lane.merge_gap * c["w"]:
                if solid and not prev["solid"]:
                    prev["solid"] = True
                    return [self._event("solid_cross", tid, c["frame"], (c["x"], c["y"]), **extra)]
                return []
        s.last_change = dict(j=j, direction=direction, solid=solid)
        out = [self._event("lane_change", tid, c["frame"], (c["x"], c["y"]), **extra)]
        if solid:
            out.append(self._event("solid_cross", tid, c["frame"], (c["x"], c["y"]), **extra))
        recent = [f for f in s.changes if c["frame"] - f <= self._multi_f]
        if recent:
            out.append(self._event("multi_lane_change", tid, c["frame"], (c["x"], c["y"]),
                                   n_changes=len(recent) + 1, **extra))
        s.changes.append(c["frame"])
        return out

    def _event(self, typ: str, tid: int, frame: int, pt, **extra) -> dict:
        return dict(type=typ, track_id=tid, frame=int(frame), t=frame / self.fps,
                    x=float(pt[0]), y=float(pt[1]), **extra)


# ---------------------------------------------------------------------------
# 검증: 정답 궤적을 프레임 순서대로 흘려 넣어 일괄 계산(lane_geometry)과 비교
# ---------------------------------------------------------------------------
def replay_clip(obj_clip: pd.DataFrame, lanes: ClipLanes, fps: float = 10.0,
                params: OnlineParams | None = None) -> list[dict]:
    det = AnomalyDetector(lanes, fps, params)
    events = []
    last = 0
    for f, g in obj_clip.sort_values("frame").groupby("frame"):
        boxes = list(zip(g.track_id, g.x1, g.y1, g.x2, g.y2))
        events += det.update(int(f), boxes)
        last = int(f)
    events += det.finish(last + 1)
    return events


def main() -> None:
    import argparse
    import time

    from .lane_geometry import EXPECTED_CROSS

    ap = argparse.ArgumentParser(description="실시간 판정기를 정답 궤적으로 검증")
    ap.add_argument("cache_dir")
    ap.add_argument("--limit", type=int, default=0, help="무작위 N개 클립만")
    ap.add_argument("--flicker", type=float, default=OnlineParams.flicker_s)
    a = ap.parse_args()
    cache = Path(a.cache_dir)
    obj = pd.read_parquet(cache / "objects_tracked.parquet")
    lanes = pd.read_parquet(cache / "lanes.parquet")
    trk = pd.read_parquet(cache / "tracks_lane.parquet")
    if a.limit:
        keep = obj.clip_id.drop_duplicates().sample(a.limit, random_state=0)
        obj, trk = obj[obj.clip_id.isin(keep)], trk[trk.clip_id.isin(keep)]
    lane_groups = dict(tuple(lanes.groupby("clip_id")))
    params = OnlineParams(flicker_s=a.flicker)
    t0, rows = time.time(), []
    for cid, g in obj.groupby("clip_id", sort=False):
        for e in replay_clip(g, ClipLanes(lane_groups.get(cid, lanes.iloc[:0])), 10.0, params):
            e["clip_id"] = cid
            rows.append(e)
    ev = pd.DataFrame(rows)
    n_frames = obj.groupby("clip_id").frame.nunique().sum()
    dt = time.time() - t0
    print(f"{obj.clip_id.nunique()}개 클립, {dt:.0f}초 (프레임당 {dt / n_frames * 1000:.2f}ms)")

    key = ["clip_id", "track_id"]
    cnt = ev[ev.type == "lane_change"].groupby(key).size().rename("online_n").reset_index()
    multi = ev[ev.type == "multi_lane_change"].groupby(key).size().rename("online_multi").reset_index()
    t = trk.merge(cnt, on=key, how="left").merge(multi, on=key, how="left").fillna(
        {"online_n": 0, "online_multi": 0})
    t["code"] = t.event_code.where(t.event_code.notna() & (t.event_code != "n8"), "배경")
    t = t[(t.code != "배경") | (t.n_frames >= 10)]
    rep = t.groupby("code").apply(lambda g: pd.Series(dict(
        n=len(g),
        기대=EXPECTED_CROSS.get(g.name, 0 if g.name == "배경" else None),
        일괄_정답률=(g.n_cross == EXPECTED_CROSS.get(g.name, 0)).mean() if EXPECTED_CROSS.get(g.name, 0) is not None else np.nan,
        실시간_정답률=(g.online_n == EXPECTED_CROSS.get(g.name, 0)).mean() if EXPECTED_CROSS.get(g.name, 0) is not None else np.nan,
        일괄과_같음=(g.online_n == g.n_cross).mean(),
        연속변경_판정=(g.online_multi > 0).mean(),
    )), include_groups=False)
    with pd.option_context("display.width", 200, "display.precision", 2):
        print(rep.to_string())


if __name__ == "__main__":
    main()
