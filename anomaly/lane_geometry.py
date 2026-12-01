"""차선 기하 모듈: 차선 폴리라인 + 차량 궤적 → 차로 위치, 차선 넘음(차로변경) 이벤트.

라벨의 leftLine 값은 차로변경 정답으로 쓸 수 없어서(gt_tracks.py 참고),
차선 폴리라인과 차량 기준점의 '부호 있는 거리'로 직접 계산한다.

핵심 아이디어
1. 한 클립의 모든 차선을 같은 방향(화면 위쪽, 즉 멀어지는 방향)으로 정렬한다.
2. 점 P와 차선 L 사이의 부호 있는 거리 sd(P, L):
   차선 진행 방향 기준 오른쪽이면 +, 왼쪽이면 −. 차선 끝을 많이 벗어나면 NaN(판단 불가).
3. 같은 차선에 대한 sd 부호가 −에서 +로(또는 반대로) 뒤집히면 그 차선을 넘은 것이다.
   흔들림 때문에 생기는 가짜 넘음을 막으려고 히스테리시스(차로폭의 일정 비율)를 둔다.
4. 차로 내 위치: 가장 가까운 왼쪽 차선과 오른쪽 차선 사이에서 0(왼쪽)~1(오른쪽).

실제 파이프라인(YOLO+ByteTrack)에서도 입력 형식(clip_id, track_id, frame, x1..y2)만 맞추면
그대로 쓸 수 있다. 차선 폴리라인은 카메라별 ROI 설정에서 읽어 오면 된다.

CLI:
    python -m anomaly.lane_geometry CACHE_DIR
    (CACHE_DIR 에 objects_tracked.parquet, lanes.parquet 필요 → objects_lane.parquet, crossings.parquet, tracks_lane.parquet 저장)
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class LaneParams:
    # 기준점·히스테리시스는 500클립 격자 실험으로 정함 (foot/0.15/0.3/0.45 × 0.05/0.1/0.15):
    # 비스듬한 카메라에서는 박스 아래 중앙이 실제 바퀴 위치보다 바깥쪽이라, 박스 높이의 30% 위가 가장 잘 맞았다.
    anchor: str = "ground"      # 차량 기준점: foot(박스 아래 중앙) | center | ground(아래에서 박스높이 ground_frac 위)
    ground_frac: float = 0.3
    extend_px: float = 25.0     # 차선 끝을 이만큼(px)까지는 연장해서 판단
    hysteresis: float = 0.1     # 차선 넘음 판정 여유 (차로폭 비율). 이 거리 이상 넘어가야 '넘었다'고 본다
    merge_gap: float = 0.5      # 같은 방향으로 연달아 넘은 두 선 간격이 차로폭의 이 비율 미만이면 겹선 → 1회로 합침
    smooth: int = 3             # 부호 있는 거리 이동 중앙값 창 크기 (프레임)
    straddle: float = 0.2       # 차선까지 거리가 차로폭의 이 비율 이하면 '차선 위에 있음'(물기)
    default_lane_w: float = 0.0 # 차로폭을 못 구할 때 대체값(0이면 박스 폭 사용)


# ---------------------------------------------------------------------------
# 차선 집합
# ---------------------------------------------------------------------------
class ClipLanes:
    """한 클립(카메라)의 차선 폴리라인 모음."""

    def __init__(self, lanes_clip: pd.DataFrame):
        lines = []
        for lid, g in lanes_clip.sort_values(["line_id", "pt"]).groupby("line_id", sort=False):
            pts = g[["x", "y"]].to_numpy(float)
            keep = np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]   # 연속 중복점 제거
            pts = pts[keep]
            if len(pts) < 2:
                continue
            lines.append(dict(line_id=int(lid), line_type=g.line_type.iloc[0], color=g.color.iloc[0], pts=pts))
        # 모든 차선을 같은 방향으로: 클립 전체 평균 방향(화면 위쪽 성분이 우선)과 같은 쪽으로 뒤집는다
        dirs = np.array([l["pts"][-1] - l["pts"][0] for l in lines]) if lines else np.zeros((0, 2))
        for l, d in zip(lines, dirs):
            if d[1] > 0:                     # 아래로 향하면 뒤집어 위(먼 쪽)로 향하게
                l["pts"] = l["pts"][::-1]
        if lines:
            ref = np.mean([l["pts"][-1] - l["pts"][0] for l in lines], axis=0)
            for l in lines:
                if np.dot(l["pts"][-1] - l["pts"][0], ref) < 0:
                    l["pts"] = l["pts"][::-1]
        self.lines = lines
        self.line_ids = np.array([l["line_id"] for l in lines], dtype=int)
        self.is_solid = np.array([l["line_type"] == "실선" for l in lines], dtype=bool)
        self.is_yellow = np.array([l["color"] == "황색" for l in lines], dtype=bool)
        self.rank = self._order()

    def __len__(self) -> int:
        return len(self.lines)

    def signed_distance(self, P: np.ndarray, extend_px: float = 25.0) -> np.ndarray:
        """점들 P(N,2) → (N, 차선수) 부호 있는 거리[px]. 오른쪽 +, 왼쪽 −, 차선 범위 밖이면 NaN."""
        out = np.full((len(P), len(self.lines)), np.nan)
        for j, l in enumerate(self.lines):
            A, B = l["pts"][:-1], l["pts"][1:]
            D = B - A
            seg_len = np.hypot(D[:, 0], D[:, 1])
            rel = P[:, None, :] - A[None, :, :]                           # (N,S,2)
            t = (rel * D[None]).sum(-1) / (seg_len ** 2)[None]
            tc = np.clip(t, 0, 1)
            diff = rel - tc[..., None] * D[None]
            dist = np.hypot(diff[..., 0], diff[..., 1])
            k = dist.argmin(1)
            n = np.arange(len(P))
            cross = D[k, 0] * rel[n, k, 1] - D[k, 1] * rel[n, k, 0]      # 이미지 좌표(y 아래)에서 + = 오른쪽
            sd = np.sign(cross) * dist[n, k]
            # 차선 양 끝 밖으로 벗어난 정도 (그 끝 선분 방향으로 연장한 거리)
            over = np.zeros(len(P))
            first, last = k == 0, k == len(A) - 1
            over[first] = np.maximum(over[first], -t[n, k][first] * seg_len[0])
            over[last] = np.maximum(over[last], (t[n, k][last] - 1) * seg_len[-1])
            # 끝을 넘어선 경우 수직거리(연장선 기준)를 써야 부호가 안정적이다
            if len(P):
                ends = over > 0
                if ends.any():
                    kk = k[ends]
                    perp = cross[ends] / seg_len[kk]
                    sd[ends] = perp
            sd[over > extend_px] = np.nan
            out[:, j] = sd
        return out

    def local_axes(self, P: np.ndarray, extend_px: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
        """점들 P(N,2) 위치의 '도로 방향'과 차로폭.

        반환: (tangent (N,2) 단위벡터 — 가장 가까운 차선의 진행 방향(화면 먼 쪽),
               lane_w (N,) — 좌우 가장 가까운 차선 사이 거리[px], 한쪽이라도 없으면 NaN)
        차선이 없거나 모두 범위 밖이면 tangent 는 NaN.
        """
        N = len(P)
        tan = np.full((N, 2), np.nan)
        best = np.full(N, np.inf)
        for j, l in enumerate(self.lines):
            A, B = l["pts"][:-1], l["pts"][1:]
            D = B - A
            seg_len = np.hypot(D[:, 0], D[:, 1])
            rel = P[:, None, :] - A[None, :, :]
            t = np.clip((rel * D[None]).sum(-1) / (seg_len ** 2)[None], 0, 1)
            diff = rel - t[..., None] * D[None]
            dist = np.hypot(diff[..., 0], diff[..., 1])
            k = dist.argmin(1)
            d = dist[np.arange(N), k]
            upd = d < best
            best[upd] = d[upd]
            tan[upd] = D[k[upd]] / seg_len[k[upd], None]
        sd = self.signed_distance(P, extend_px)
        tan[~np.isfinite(sd).any(1)] = np.nan
        pos = np.where(sd > 0, sd, np.inf).min(1, initial=np.inf)
        neg = np.where(sd < 0, -sd, np.inf).min(1, initial=np.inf)
        lane_w = np.where(np.isfinite(pos) & np.isfinite(neg), pos + neg, np.nan)
        return tan, lane_w

    def _order(self) -> np.ndarray:
        """차선의 왼쪽→오른쪽 순위. 각 차선이 다른 차선의 오른쪽에 몇 개나 있는지로 정한다."""
        L = len(self.lines)
        rank = np.zeros(L, dtype=int)
        for j, l in enumerate(self.lines):
            sd = self.signed_distance(l["pts"], extend_px=1e9)           # j의 점들이 다른 차선 기준 어느 쪽인지
            med = np.nanmedian(sd, axis=0)
            med[j] = np.nan
            rank[j] = int(np.sum(med > 0))
        return rank


# ---------------------------------------------------------------------------
# 박스 단위 차로 위치
# ---------------------------------------------------------------------------
def anchor_points(df: pd.DataFrame, p: LaneParams) -> np.ndarray:
    cx = (df.x1.to_numpy() + df.x2.to_numpy()) / 2
    if p.anchor == "center":
        y = (df.y1.to_numpy() + df.y2.to_numpy()) / 2
    elif p.anchor == "ground":
        y = df.y2.to_numpy() - p.ground_frac * (df.y2.to_numpy() - df.y1.to_numpy())
    else:
        y = df.y2.to_numpy()
    return np.c_[cx, y]


def lane_position(sd: np.ndarray, lanes: ClipLanes, box_w: np.ndarray, p: LaneParams) -> pd.DataFrame:
    """부호 있는 거리 행렬 → 박스별 차로 위치 정보."""
    N = len(sd)
    pos = np.where(sd > 0, sd, np.inf)        # 내 왼쪽에 있는 차선(나는 그 차선의 오른쪽)
    neg = np.where(sd < 0, -sd, np.inf)       # 내 오른쪽에 있는 차선
    has = len(lanes) > 0
    li = pos.argmin(1) if has else np.zeros(N, int)
    ri = neg.argmin(1) if has else np.zeros(N, int)
    n = np.arange(N)
    dl = pos[n, li] if has else np.full(N, np.inf)
    dr = neg[n, ri] if has else np.full(N, np.inf)
    both = np.isfinite(dl) & np.isfinite(dr)
    lane_w = np.where(both, dl + dr, np.nan)
    offset = np.where(both, dl / lane_w, np.nan)            # 0=왼쪽 차선 위, 0.5=차로 가운데, 1=오른쪽 차선 위
    left_id = np.where(np.isfinite(dl), lanes.line_ids[li] if has else -1, -1)
    right_id = np.where(np.isfinite(dr), lanes.line_ids[ri] if has else -1, -1)
    lane_idx = np.where(np.isfinite(dl), (lanes.rank[li] + 1) if has else 0, 0)  # 0 = 가장 왼쪽 차선보다 왼쪽
    near = np.fmin(dl, dr)
    w_ref = np.where(np.isfinite(lane_w), lane_w, p.default_lane_w or np.nan)
    w_ref = np.where(np.isfinite(w_ref), w_ref, box_w)
    edge = near / w_ref
    near_solid = np.where(dl <= dr, lanes.is_solid[li] if has else False, lanes.is_solid[ri] if has else False)
    return pd.DataFrame(dict(
        lane_idx=lane_idx.astype(int), lane_offset=offset, lane_w=lane_w,
        left_line_id=left_id.astype(int), right_line_id=right_id.astype(int),
        edge_dist=edge, on_line=edge < p.straddle, near_solid=near_solid & np.isfinite(near),
    ))


# ---------------------------------------------------------------------------
# 차선 넘음 이벤트
# ---------------------------------------------------------------------------
def _rolling_nanmedian(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    return pd.Series(x).rolling(w, center=True, min_periods=1).median().to_numpy()


def detect_crossings(frames: np.ndarray, sd: np.ndarray, w_ref: np.ndarray,
                     lanes: ClipLanes, p: LaneParams) -> list[dict]:
    """한 궤적의 (T, 차선수) 부호 있는 거리 → 차선 넘음 이벤트 목록.

    히스테리시스: |sd| > hysteresis*차로폭 일 때만 상태(왼/오른쪽)를 확정한다.
    상태가 뒤집히면 넘음 1회. 넘음 시각은 부호가 실제로 바뀐 프레임.
    """
    events = []
    margin = p.hysteresis * w_ref
    for j in range(sd.shape[1]):
        s = _rolling_nanmedian(sd[:, j], p.smooth)
        state, last_sign_frame, prev_sign = 0, None, 0
        for t in range(len(s)):
            v = s[t]
            if not np.isfinite(v):
                continue
            sg = 1 if v > 0 else -1
            if sg != prev_sign:
                last_sign_frame = frames[t]
                prev_sign = sg
            if abs(v) <= margin[t]:
                continue
            if state != 0 and sg != state:
                events.append(dict(
                    line_id=int(lanes.line_ids[j]), frame=int(last_sign_frame),
                    direction="L2R" if sg > 0 else "R2L",
                    solid=bool(lanes.is_solid[j]), yellow=bool(lanes.is_yellow[j]),
                    _j=j, _t=t,
                ))
            state = sg
    events.sort(key=lambda e: e["frame"])
    return _merge_double_lines(events, sd, w_ref, p)


def _merge_double_lines(events: list[dict], sd: np.ndarray, w_ref: np.ndarray, p: LaneParams) -> list[dict]:
    """겹선(간격이 좁은 두 선)을 같은 방향으로 연달아 넘은 것은 차로변경 1회로 합친다.

    두 선의 간격 = 그 시점 차량 위치에서 잰 두 선의 부호 있는 거리 차이.
    합칠 때 실선·황색 여부는 '둘 중 하나라도'로 남긴다.
    """
    out: list[dict] = []
    for e in events:
        if out and out[-1]["direction"] == e["direction"]:
            prev = out[-1]
            t = e["_t"]
            gap = abs(sd[t, e["_j"]] - sd[t, prev["_j"]]) if np.isfinite(sd[t, prev["_j"]]) else np.inf
            if gap < p.merge_gap * w_ref[t]:
                prev["solid"] = prev["solid"] or e["solid"]
                prev["yellow"] = prev["yellow"] or e["yellow"]
                continue
        out.append(e)
    for e in out:
        e.pop("_j"), e.pop("_t")
    return out


# ---------------------------------------------------------------------------
# 전체 데이터에 적용
# ---------------------------------------------------------------------------
def annotate_clip(obj: pd.DataFrame, lanes: ClipLanes, p: LaneParams) -> tuple[pd.DataFrame, list[dict]]:
    """한 클립의 박스(track_id 포함) → (박스별 차로 위치, 차선 넘음 이벤트)."""
    obj = obj.sort_values(["track_id", "frame"])
    P = anchor_points(obj, p)
    sd = lanes.signed_distance(P, p.extend_px)
    box_w = (obj.x2 - obj.x1).to_numpy()
    pos = lane_position(sd, lanes, box_w, p)
    pos.index = obj.index
    # 궤적별 차로폭: 중앙값으로 안정화 (없으면 박스 폭의 2배 ≈ 차로폭)
    w = pd.Series(pos.lane_w.to_numpy(), index=obj.index)
    tids = obj.track_id.to_numpy()
    w_trk = w.groupby(tids).transform("median").to_numpy()
    w_ref = np.where(np.isfinite(w_trk), w_trk, 2.0 * box_w)
    events = []
    starts = np.r_[0, np.flatnonzero(np.diff(tids)) + 1, len(tids)]
    frames = obj.frame.to_numpy()
    for a, b in zip(starts[:-1], starts[1:]):
        for e in detect_crossings(frames[a:b], sd[a:b], w_ref[a:b], lanes, p):
            e["track_id"] = int(tids[a])
            events.append(e)
    return pos, events


def annotate_all(objects: pd.DataFrame, lanes_df: pd.DataFrame, p: LaneParams = LaneParams(),
                 verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """objects_tracked + lanes → (차로 위치 열이 붙은 objects, crossings 표)."""
    lane_groups = dict(tuple(lanes_df.groupby("clip_id")))
    parts, ev_rows = [], []
    t0 = time.time()
    clips = objects.clip_id.unique()
    for i, (cid, g) in enumerate(objects.groupby("clip_id", sort=False)):
        lanes = ClipLanes(lane_groups.get(cid, lanes_df.iloc[:0]))
        pos, ev = annotate_clip(g, lanes, p)
        parts.append(pos)
        for e in ev:
            e["clip_id"] = cid
        ev_rows.extend(ev)
        if verbose and (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(clips)} clips  {time.time() - t0:.0f}s")
    pos = pd.concat(parts)
    out = objects.join(pos)
    cols = ["clip_id", "track_id", "frame", "line_id", "direction", "solid", "yellow"]
    crossings = pd.DataFrame(ev_rows, columns=cols)
    return out, crossings


def summarize_lanes(obj: pd.DataFrame, crossings: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    """궤적 요약(tracks)에 차로 관련 열을 붙인다."""
    key = ["clip_id", "track_id"]
    c = crossings.groupby(key).agg(
        n_cross=("line_id", "size"), n_solid_cross=("solid", "sum"), n_yellow_cross=("yellow", "sum"),
        first_cross_frame=("frame", "min"),
    )
    o = obj.groupby(key).agg(
        lane_start=("lane_idx", "first"), lane_end=("lane_idx", "last"),
        on_line_frames=("on_line", "sum"), offset_std=("lane_offset", "std"),
    )
    out = tracks.merge(o, on=key, how="left").merge(c, on=key, how="left")
    for col in ["n_cross", "n_solid_cross", "n_yellow_cross"]:
        out[col] = out[col].fillna(0).astype(int)
    # 가장 긴 연속 '차선 위' 구간 (차선 물기 판단용)
    runs = obj.groupby(key).on_line.apply(_max_run).rename("on_line_max_run")
    return out.merge(runs, on=key, how="left")


def _max_run(s: pd.Series) -> int:
    v = s.to_numpy(bool)
    if not v.any():
        return 0
    d = np.diff(np.r_[0, v.astype(int), 0])
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


# 시나리오별 '기대 차로변경 횟수' (데이터 설명서의 시나리오 정의로 추정한 값, 검증 참고용)
EXPECTED_CROSS = {
    "n1": 1, "n2": 0, "n3": 1, "n4": 0, "n5": 2, "n6": 0, "n7": 1,
    "an1": 1, "an2": 1, "an3": 1, "an4": None, "an5": 2, "an6": 1, "an7": 1,
}
# an4(차선 물기)는 넘음 횟수가 아니라 '선 위에 오래 머무름(on_line_max_run)'으로 본다.


def validation_report(trk: pd.DataFrame) -> pd.DataFrame:
    """이벤트 차량을 코드별로 묶어 넘음 횟수 분포를 보여준다."""
    ev = trk[trk.event_code.notna() & (trk.event_code != "n8")]
    rows = []
    for code, g in ev.groupby("event_code"):
        exp = EXPECTED_CROSS.get(code)
        rows.append(dict(
            code=code, n=len(g), expected=exp,
            cross0=(g.n_cross == 0).mean(), cross1=(g.n_cross == 1).mean(), cross2=(g.n_cross == 2).mean(),
            cross3p=(g.n_cross >= 3).mean(), match=(g.n_cross == exp).mean() if exp is not None else np.nan,
            solid_any=(g.n_solid_cross > 0).mean(), on_line_med=g.on_line_max_run.median(),
        ))
    bg = trk[trk.event_code.isna() | (trk.event_code == "n8")]
    bg = bg[bg.n_frames >= 10]
    rows.append(dict(code="n8(배경,10f+)", n=len(bg), expected=0, cross0=(bg.n_cross == 0).mean(),
                     cross1=(bg.n_cross == 1).mean(), cross2=(bg.n_cross == 2).mean(),
                     cross3p=(bg.n_cross >= 3).mean(), match=(bg.n_cross == 0).mean(),
                     solid_any=(bg.n_solid_cross > 0).mean(), on_line_med=bg.on_line_max_run.median()))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="차선 기하: 차로 위치·차선 넘음 계산")
    ap.add_argument("cache_dir")
    ap.add_argument("--anchor", default=LaneParams.anchor, choices=["foot", "center", "ground"])
    ap.add_argument("--ground-frac", type=float, default=LaneParams.ground_frac)
    ap.add_argument("--merge-gap", type=float, default=LaneParams.merge_gap)
    ap.add_argument("--hysteresis", type=float, default=LaneParams.hysteresis)
    ap.add_argument("--smooth", type=int, default=LaneParams.smooth)
    ap.add_argument("--limit", type=int, default=0, help="무작위 N개 클립만 (빠른 실험용)")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    cache = Path(a.cache_dir)
    p = LaneParams(anchor=a.anchor, ground_frac=a.ground_frac, hysteresis=a.hysteresis,
                   smooth=a.smooth, merge_gap=a.merge_gap)

    objects = pd.read_parquet(cache / "objects_tracked.parquet")
    lanes = pd.read_parquet(cache / "lanes.parquet")
    tracks = pd.read_parquet(cache / "tracks.parquet")
    if a.limit:
        keep = objects.clip_id.drop_duplicates().sample(a.limit, random_state=0)
        objects = objects[objects.clip_id.isin(keep)]
        tracks = tracks[tracks.clip_id.isin(keep)]

    t0 = time.time()
    obj, crossings = annotate_all(objects, lanes, p)
    trk = summarize_lanes(obj, crossings, tracks)
    print(f"done in {time.time() - t0:.0f}s: {len(obj):,} boxes, {len(crossings):,} crossings")
    print(f"차로 위치 계산 가능 비율(좌우 차선 모두 보임): {obj.lane_offset.notna().mean():.1%}")
    with pd.option_context("display.width", 200, "display.precision", 2):
        print(validation_report(trk).to_string(index=False))
    if not a.no_save:
        obj.to_parquet(cache / "objects_lane.parquet")
        crossings.to_parquet(cache / "crossings.parquet")
        trk.to_parquet(cache / "tracks_lane.parquet")
        print("saved objects_lane.parquet, crossings.parquet, tracks_lane.parquet")


if __name__ == "__main__":
    main()
