"""급회피·급감속·정지 판정 (프레임 단위, 실시간).

장애물 앞에서 차량이 보이는 반응을 잡는다.
- swerve     (급회피)  : 옆으로 빠르게 움직임. 차선을 넘지 않고 차로 안에서 비켜 가는 경우도 잡힌다
- hard_brake (급감속)  : 짧은 시간에 속도가 크게 떨어짐
- stop       (정지)    : 도로 위에서 일정 시간 이상 멈춤 (사고·고장 차량 자체일 수도 있음)

원근 보정
  화면 먼 곳의 차는 같은 속도라도 픽셀이 적게 움직인다. 그래서 속도를 차 크기 기준으로 잰다.
  - 옆 방향 속도  v_lat  : 1초에 '차로폭' 몇 개만큼 옆으로 움직였나   (차로폭 = 좌우 차선 사이 픽셀)
  - 앞 방향 속도  v_long : 1초에 '차 길이(박스 높이)' 몇 개만큼 갔나
  방향은 그 위치에서 가장 가까운 차선의 방향을 '도로 방향'으로 쓴다.

정체 구간 처리
  신호 대기·정체로 여러 차가 함께 느려지는 것은 장애물 반응이 아니다.
  화면 안 차량의 절반 이상이 느리면 '정체'로 보고 급감속·정지 판정을 멈춘다.

    det = MotionDetector(lanes, fps)
    for frame, boxes in ...:                 # boxes: [(track_id, x1, y1, x2, y2), ...]
        events = det.update(frame, boxes)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .lane_geometry import ClipLanes, LaneParams, anchor_points

MOTION_TYPES = ("swerve", "hard_brake", "stop")


@dataclass
class MotionParams:
    lane: LaneParams = None           # 기준점 설정 (None 이면 LaneParams 기본값)
    # 기준값은 AI Hub 정상 차량 분포로 정함 (500클립 실험: 창 0.5/0.8/1.0/1.2초 × 최소 차로폭 0/40/60/80px)
    # 결과 (커브 보정 포함): 급회피 오탐 직진 0%, 정상 차로변경 0.8%, 배경 1.2% / 2개 차로 연속 변경 42.5% 검출
    #                     급감속 오탐 정상 차량 0%, 배경 0.5%
    vel_window_s: float = 1.0         # 속도 계산 창 (최근 이 시간 동안 위치에 직선 맞춤)
    min_lane_px: float = 60.0         # 차로폭이 이 픽셀 미만인 먼 곳은 옆 방향 속도 계산 안 함 (40px: 직진 오탐 7%, 60px: 0.9%)
    border_px: float = 3.0            # 화면 가장자리에서 이 픽셀 안에 닿은 박스는 제외
    # 급회피: 옆 방향 속도 (차로폭/초). 정상 차로변경은 차로 1개를 3~5초에 옮겨 0.2~0.4 수준
    swerve_v: float = 0.6
    # 급감속: brake_window_s 초 안의 최고 속도 대비 지금 속도 (차 길이/초)
    brake_window_s: float = 1.0
    brake_drop: float = 2.0           # 이만큼 이상 떨어지고
    brake_ratio: float = 0.5          # 최고 속도의 이 비율 이상 떨어지고
    brake_min_speed: float = 1.5      # 최고 속도가 이 이상이었을 때만
    # 정지
    stop_v: float = 0.25              # 이 속도 미만이면 멈춤
    stop_s: float = 2.0               # 이 시간 이상 멈추면 정지 이벤트
    # 정체
    congestion_slow_v: float = 0.8    # 이 속도 미만인 차를 '느린 차'로 본다
    congestion_frac: float = 0.5      # 느린 차 비율이 이 이상이고
    congestion_min: int = 3           # 속도를 아는 차가 이 대수 이상이면 정체
    congestion_hold_s: float = 2.0    # 정체가 풀려도 이 시간 동안은 정체로 유지
    event_gap_s: float = 2.0          # 같은 차·같은 종류 이벤트 최소 간격

    def __post_init__(self):
        if self.lane is None:
            self.lane = LaneParams()


class _Motion:
    def __init__(self, maxlen: int):
        self.hist: deque = deque(maxlen=maxlen)       # (frame, x, y)
        self.scale_lat: deque = deque(maxlen=maxlen)  # 차로폭 px
        self.scale_long: deque = deque(maxlen=maxlen) # 박스 높이 px
        self.speeds: deque = deque(maxlen=maxlen)     # (frame, 속력)
        self.v_lat = self.v_long = self.speed = np.nan
        self.stop_since: int | None = None
        self.stop_reported = False
        self.last_event: dict[str, int] = {}
        self.last_seen = 0
        # 기준값 정하기용 기록 (판정과 무관)
        self.max_vlat = 0.0
        self.max_drop = 0.0
        self.max_drop_ratio = 0.0
        self.max_stop_f = 0
        self.n_valid = 0
        self.congested_frames = 0


class MotionDetector:
    """급회피·급감속·정지 판정기. 카메라(차선 설정) 1개당 1개."""

    def __init__(self, lanes: ClipLanes, fps: float, params: MotionParams | None = None,
                 frame_wh: tuple[int, int] | None = None):
        self.lanes, self.fps = lanes, float(fps)
        self.frame_wh = frame_wh          # (폭, 높이). 주면 화면 가장자리에 잘린 박스를 제외한다
        self.p = params or MotionParams()
        self.tracks: dict[int, _Motion] = {}
        self._vel_f = max(2, round(self.p.vel_window_s * self.fps))
        self._brake_f = self.p.brake_window_s * self.fps
        self._stop_f = self.p.stop_s * self.fps
        self._gap_f = self.p.event_gap_s * self.fps
        self._hold_f = self.p.congestion_hold_s * self.fps
        self._maxlen = int(max(self._vel_f, self._brake_f) + 2)
        self.congested_until = -1
        self.congested = False

    # -- 공개 함수 ----------------------------------------------------------
    def update(self, frame: int, boxes) -> list[dict]:
        boxes = list(boxes)
        events: list[dict] = []
        if boxes:
            arr = np.asarray([b[1:5] for b in boxes], dtype=float)
            P = anchor_points(pd.DataFrame(arr, columns=["x1", "y1", "x2", "y2"]), self.p.lane)
            if len(self.lanes):
                tan, lane_w = self.lanes.local_axes(P, self.p.lane.extend_px)
            else:
                tan, lane_w = np.full((len(P), 2), np.nan), np.full(len(P), np.nan)
            if self.frame_wh is not None:
                W, H = self.frame_wh
                b = self.p.border_px
                border = (arr[:, 0] <= b) | (arr[:, 1] <= b) | (arr[:, 2] >= W - b) | (arr[:, 3] >= H - b)
            else:
                border = np.zeros(len(arr), bool)
            for (tid, *_), pt, tg, lw, (x1, y1, x2, y2), bd in zip(boxes, P, tan, lane_w, arr, border):
                self._observe(int(tid), frame, pt, tg, lw, x2 - x1, y2 - y1, bool(bd))

        # 장면 단위: 정체 여부
        sp = [m.speed for m in self.tracks.values() if m.last_seen == frame and np.isfinite(m.speed)]
        if len(sp) >= self.p.congestion_min and np.mean(np.array(sp) < self.p.congestion_slow_v) >= self.p.congestion_frac:
            self.congested_until = frame + self._hold_f
        self.congested = frame <= self.congested_until

        for tid, m in self.tracks.items():
            if m.last_seen == frame:
                events += self._judge(tid, m, frame)
        for tid in [t for t, m in self.tracks.items() if frame - m.last_seen > self.fps]:
            del self.tracks[tid]
        return events

    # -- 내부 -------------------------------------------------------------
    def _observe(self, tid, frame, pt, tg, lane_w, box_w, box_h, on_border=False) -> None:
        m = self.tracks.get(tid)
        if m is None:
            m = self.tracks[tid] = _Motion(self._maxlen)
        m.last_seen = frame
        if on_border:                    # 화면 가장자리에 잘린 박스는 크기·위치가 틀려서 쓰지 않는다
            m.v_lat = m.v_long = m.speed = np.nan
            return
        tx, ty = (float(tg[0]), float(tg[1])) if np.all(np.isfinite(tg)) else (np.nan, np.nan)
        m.hist.append((frame, float(pt[0]), float(pt[1]), tx, ty))
        m.scale_lat.append(lane_w if np.isfinite(lane_w) else 2.0 * box_w)   # 차로폭 ≈ 승용차 폭의 2배
        m.scale_long.append(max(box_h, 1.0))
        m.v_lat = m.v_long = m.speed = np.nan

        h = [r for r in m.hist if frame - r[0] < self._vel_f]
        if len(h) < 3 or h[-1][0] - h[0][0] < self._vel_f * 0.6:
            return
        a = np.asarray(h, dtype=float)
        t = (a[:, 0] - a[-1, 0]) / self.fps
        step = np.diff(a[:, 1:3], axis=0)           # 프레임 사이 이동
        tan = a[1:, 3:5]                            # 그 순간 위치의 도로 방향 (커브에서도 맞게)
        if not np.all(np.isfinite(tan)):            # 차선 정보가 없으면 자기 이동 방향을 도로 방향으로
            mv = a[-1, 1:3] - a[0, 1:3]
            n = np.hypot(*mv)
            if n < 1e-6:
                m.v_lat, m.v_long, m.speed = 0.0, 0.0, 0.0
                m.speeds.append((frame, 0.0))
                return
            tan = np.tile(mv / n, (len(step), 1))
        # 이동을 매 순간의 도로 방향 / 옆 방향으로 나눠 누적
        s = np.r_[0, np.cumsum((step * tan).sum(1))]                              # 도로 방향 성분
        q = np.r_[0, np.cumsum(tan[:, 0] * step[:, 1] - tan[:, 1] * step[:, 0])]  # 옆 방향 성분 (오른쪽 +)
        vs = np.polyfit(t, s, 1)[0]
        vq = np.polyfit(t, q, 1)[0]
        m.v_long = vs / np.median(list(m.scale_long)[-len(h):])
        lat_scale = np.median(list(m.scale_lat)[-len(h):])
        # 너무 먼 곳(차로폭이 몇 픽셀뿐)은 박스 떨림이 크게 부풀려져서 옆 방향 속도를 믿지 않는다
        m.v_lat = vq / lat_scale if lat_scale >= self.p.min_lane_px else np.nan
        lat = 0.0 if not np.isfinite(m.v_lat) else 0.5 * m.v_lat
        m.speed = float(np.hypot(m.v_long, lat))   # 옆 성분은 단위가 달라 절반 반영
        m.speeds.append((frame, m.speed))
        m.n_valid += 1

    def _judge(self, tid, m: _Motion, frame) -> list[dict]:
        p = self.p
        out = []
        if not np.isfinite(m.speed):
            return out
        if self.congested:
            m.congested_frames += 1
        pt = m.hist[-1][1:]

        # 급회피
        m.max_vlat = max(m.max_vlat, abs(m.v_lat))
        if abs(m.v_lat) >= p.swerve_v:
            out += self._emit(m, "swerve", tid, frame, pt, v_lat=round(float(m.v_lat), 2),
                              direction="R" if m.v_lat > 0 else "L")

        # 급감속
        recent = [v for f, v in m.speeds if frame - f <= self._brake_f]
        vmax = max(recent)
        drop = vmax - m.speed
        if vmax >= p.brake_min_speed:
            m.max_drop = max(m.max_drop, drop)
            m.max_drop_ratio = max(m.max_drop_ratio, drop / vmax)
        if (not self.congested and vmax >= p.brake_min_speed and drop >= p.brake_drop
                and drop >= p.brake_ratio * vmax):
            out += self._emit(m, "hard_brake", tid, frame, pt, speed_before=round(vmax, 2),
                              speed_now=round(float(m.speed), 2))

        # 정지
        if m.speed < p.stop_v:
            if m.stop_since is None:
                m.stop_since, m.stop_reported = frame, False
            dur = frame - m.stop_since
            m.max_stop_f = max(m.max_stop_f, dur)
            if not m.stop_reported and not self.congested and dur >= self._stop_f:
                m.stop_reported = True
                out += self._emit(m, "stop", tid, frame, pt, stopped_s=round(dur / self.fps, 1))
        elif m.speed > 2 * p.stop_v:
            m.stop_since = None
        return out

    def _emit(self, m: _Motion, typ, tid, frame, pt, **extra) -> list[dict]:
        last = m.last_event.get(typ, -10 ** 9)
        if frame - last < self._gap_f:
            return []
        m.last_event[typ] = frame
        return [dict(type=typ, track_id=tid, frame=int(frame), t=frame / self.fps,
                     x=float(pt[0]), y=float(pt[1]), **extra)]


# ---------------------------------------------------------------------------
# 기준값 정하기: AI Hub 정답 궤적을 흘려 넣어 차량별 최댓값 분포를 본다
# ---------------------------------------------------------------------------
def replay_stats(obj: pd.DataFrame, lanes_df: pd.DataFrame, fps: float = 10.0,
                 params: MotionParams | None = None,
                 sizes: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """반환: (차량별 기록 표, 이벤트 표). sizes: clip_id -> (폭, 높이)"""
    lane_groups = dict(tuple(lanes_df.groupby("clip_id")))
    rows, evs = [], []
    for cid, g in obj.groupby("clip_id", sort=False):
        det = MotionDetector(ClipLanes(lane_groups.get(cid, lanes_df.iloc[:0])), fps, params,
                             frame_wh=(sizes or {}).get(cid))
        seen: dict[int, _Motion] = {}
        for f, fg in g.sort_values("frame").groupby("frame"):
            for e in det.update(int(f), zip(fg.track_id, fg.x1, fg.y1, fg.x2, fg.y2)):
                e["clip_id"] = cid
                evs.append(e)
            seen.update(det.tracks)
        for tid, m in seen.items():
            rows.append(dict(clip_id=cid, track_id=tid, max_vlat=m.max_vlat, max_drop=m.max_drop,
                             max_drop_ratio=m.max_drop_ratio, max_stop_s=m.max_stop_f / fps,
                             n_valid=m.n_valid, congested=m.congested_frames / max(m.n_valid, 1)))
    return pd.DataFrame(rows), pd.DataFrame(evs)


def main() -> None:
    import argparse
    import time
    from pathlib import Path

    ap = argparse.ArgumentParser(description="급회피·급감속·정지 판정: AI Hub 정답 궤적으로 분포·오탐률 확인")
    ap.add_argument("cache_dir")
    ap.add_argument("--limit", type=int, default=0, help="무작위 N개 클립만")
    a = ap.parse_args()
    cache = Path(a.cache_dir)
    obj = pd.read_parquet(cache / "objects_tracked.parquet")
    lanes = pd.read_parquet(cache / "lanes.parquet")
    trk = pd.read_parquet(cache / "tracks_lane.parquet")
    if a.limit:
        keep = obj.clip_id.drop_duplicates().sample(a.limit, random_state=0)
        obj = obj[obj.clip_id.isin(keep)]
    clips = pd.read_csv(cache / "clips.csv")
    sizes = {c: (w, h) for c, w, h in zip(clips.clip_id, clips.width, clips.height)}
    t0 = time.time()
    st, ev = replay_stats(obj, lanes, sizes=sizes)
    print(f"{obj.clip_id.nunique()}개 클립, {time.time() - t0:.0f}초")
    st = st.merge(trk[["clip_id", "track_id", "event_code", "n_frames", "n_cross"]], on=["clip_id", "track_id"])
    st["group"] = st.event_code.where(st.event_code.notna() & (st.event_code != "n8"), "배경")
    st = st[(st.n_valid >= 5)]
    q = [0.5, 0.9, 0.99]
    with pd.option_context("display.width", 220, "display.precision", 2):
        for col in ["max_vlat", "max_drop", "max_drop_ratio", "max_stop_s", "congested"]:
            print(f"\n[{col}] 분위수 (50% / 90% / 99%)")
            print(st.groupby("group")[col].quantile(q).unstack().round(2).T.to_string())
        if len(ev):
            key = ["clip_id", "track_id"]
            ev2 = ev.merge(st[key + ["group"]], on=key)
            rate = ev2.drop_duplicates(key + ["type"]).groupby(["group", "type"]).size().unstack(fill_value=0)
            rate = (rate.reindex(index=st.groupby("group").size().index, fill_value=0)
                    .div(st.groupby("group").size(), axis=0).reindex(columns=list(MOTION_TYPES), fill_value=0))
            print("\n[이벤트가 1번 이상 난 차량 비율]")
            print((rate * 100).round(1).to_string())


if __name__ == "__main__":
    main()
