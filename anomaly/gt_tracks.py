"""GT 궤적 생성: 프레임마다 다시 매겨진 라벨 bbox를 '같은 차량'끼리 이어 붙여 track_id를 부여한다.

왜 필요한가
    비정상주행 데이터의 객체 id는 프레임마다 새로 매겨져서, 그대로는 한 차량의 움직임(궤적)을 알 수 없다.
    정답 bbox끼리 연결해 두면
      1) 이상주행 규칙을 '검출·추적이 완벽하다고 가정한' 조건에서 평가할 수 있고
      2) 이벤트 차량(DrivingType이 붙은 차)의 궤적을 차량 단위 정답으로 쓸 수 있다.

연결 방법 (클립 단위, 10fps)
    - 직전 위치 + 속도로 이번 프레임 위치를 예측 (등속 가정)
    - 비용 = (1 - IoU) + 중심거리/박스크기 + 라벨 불일치 벌점
    - 헝가리안 알고리즘으로 전체 최적 1:1 매칭, 비용이 기준을 넘으면 연결하지 않음
    - 라벨이 잠깐 빠진 프레임(gap)은 max_gap 프레임까지 같은 궤적으로 이어 줌
    측정값(VL 전체): 연속 프레임 이벤트 차량 IoU 1%분위 0.30, 이동량/박스크기 99%분위 0.5
    → 프레임 간 움직임이 작아서 IoU 위주 매칭으로 충분하다.

사용 예:
    python -m anomaly.gt_tracks "cache_VL 폴더"
    → objects_tracked.parquet (objects + track_id), tracks.parquet (궤적 요약) 저장 + 품질 지표 출력
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass
class LinkParams:
    max_gap: int = 5            # 라벨이 빠져도 이어 줄 최대 프레임 수 (0.5초)
    max_cost: float = 2.0       # 이보다 비싼 매칭은 버린다 (1.2 → 2.0: 가까이서 빠른 차가 첫 프레임에 끊기던 문제 해결,
                                #  샘플 800클립 기준 1프레임짜리 조각 2.4% → 0.25%, 이벤트 단일궤적 92% → 96%)
    dist_weight: float = 1.0    # 중심거리 항 가중치
    cat_penalty: float = 0.3    # 차종이 다를 때 벌점
    code_penalty: float = 1.0   # 둘 다 이벤트인데 코드가 다를 때 벌점
    vel_alpha: float = 0.5      # 속도 갱신 지수평활 계수


_BIG = 1e6


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,4), (M,4) xyxy → (N,M) IoU."""
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


class _Track:
    __slots__ = ("tid", "box", "vel", "last_frame", "category", "code")

    def __init__(self, tid, box, frame, category, code):
        self.tid, self.box, self.vel = tid, box.astype(float), np.zeros(2)
        self.last_frame, self.category, self.code = frame, category, code

    def predict(self, frame: int) -> np.ndarray:
        """등속 가정으로 frame 시점의 박스를 예측."""
        shift = self.vel * (frame - self.last_frame)
        return self.box + np.array([shift[0], shift[1], shift[0], shift[1]])

    def update(self, box, frame, category, code, alpha):
        dt = max(1, frame - self.last_frame)
        c_old = (self.box[:2] + self.box[2:]) / 2
        c_new = (box[:2] + box[2:]) / 2
        self.vel = (1 - alpha) * self.vel + alpha * (c_new - c_old) / dt
        self.box, self.last_frame, self.category = box.astype(float), frame, category
        if code != "n8":                 # 이벤트 코드는 한 번 붙으면 유지 (이벤트 전후는 '정상'으로 라벨링됨)
            self.code = code


def link_clip(df: pd.DataFrame, p: LinkParams = LinkParams()) -> np.ndarray:
    """한 클립의 objects 행들(df)에 대해 track_id 배열을 반환 (df 순서와 동일, 0부터)."""
    track_ids = np.full(len(df), -1, dtype=int)
    boxes = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    cats, codes, frames = df["category"].to_numpy(), df["code"].to_numpy(), df["frame"].to_numpy()
    active: list[_Track] = []
    next_id = 0

    for f in np.unique(frames):
        rows = np.flatnonzero(frames == f)
        # 오래 끊긴 궤적은 종료
        active = [t for t in active if f - t.last_frame <= p.max_gap + 1]
        matched_rows = set()

        if active and len(rows):
            pred = np.stack([t.predict(f) for t in active])
            det = boxes[rows]
            iou = _iou_matrix(pred, det)
            # 중심거리를 두 박스 평균 크기로 나눠 원근(멀면 작음)에 덜 민감하게
            pc = (pred[:, :2] + pred[:, 2:]) / 2
            dc = (det[:, :2] + det[:, 2:]) / 2
            ps = np.sqrt(np.clip((pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1]), 1, None))
            ds = np.sqrt(np.clip((det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1]), 1, None))
            dist = np.linalg.norm(pc[:, None] - dc[None], axis=2) / ((ps[:, None] + ds[None]) / 2)
            cost = (1 - iou) + p.dist_weight * dist
            # 라벨 일관성 벌점
            t_cat = np.array([t.category for t in active])
            t_code = np.array([t.code for t in active])
            d_cat, d_code = cats[rows], codes[rows]
            cost += p.cat_penalty * (t_cat[:, None] != d_cat[None])
            both_event = (t_code[:, None] != "n8") & (d_code[None] != "n8")
            cost += p.code_penalty * (both_event & (t_code[:, None] != d_code[None]))
            cost[(iou <= 0) & (dist > 1.0)] = _BIG          # 겹치지도 않고 멀면 후보에서 제외

            ti, di = linear_sum_assignment(cost)
            for a, b in zip(ti, di):
                if cost[a, b] > p.max_cost:
                    continue
                r = rows[b]
                t = active[a]
                t.update(boxes[r], f, cats[r], codes[r], p.vel_alpha)
                track_ids[r] = t.tid
                matched_rows.add(r)

        for r in rows:                                       # 짝을 못 찾은 박스 → 새 궤적
            if r in matched_rows:
                continue
            t = _Track(next_id, boxes[r], f, cats[r], codes[r])
            next_id += 1
            active.append(t)
            track_ids[r] = t.tid
    return track_ids


def link_all(objects: pd.DataFrame, p: LinkParams = LinkParams(), verbose: bool = True) -> pd.DataFrame:
    """전체 objects 표에 track_id 열을 붙여 반환."""
    obj = objects[(objects.x2 > objects.x1) & (objects.y2 > objects.y1)]   # 크기 0 이하인 잘못된 박스 제거
    dropped = len(objects) - len(obj)
    obj = obj.sort_values(["clip_id", "frame", "obj_id"]).reset_index(drop=True)
    out = np.empty(len(obj), dtype=int)
    t0 = time.time()
    groups = obj.groupby("clip_id", sort=False).indices
    for k, (cid, idx) in enumerate(groups.items(), 1):
        out[idx] = link_clip(obj.iloc[idx], p)
        if verbose and k % 1000 == 0:
            print(f"  {k}/{len(groups)} 클립 ({time.time() - t0:.0f}s)")
    obj["track_id"] = out
    if verbose and dropped:
        print(f"  크기 0 이하 박스 {dropped}개 제외")
    return obj


# ---------------------------------------------------------------------------
# 궤적 요약 + GT 차로변경
# ---------------------------------------------------------------------------
def _stable_sequence(values: list[str], min_run: int) -> list[str]:
    """leftLine 시퀀스에서 min_run 프레임 이상 유지된 값만 남겨 순서대로 압축.
    (라벨이 한두 프레임 튀는 노이즈를 차로변경으로 세지 않기 위함)"""
    runs, prev, n = [], None, 0
    for v in values + [None]:
        if v == prev:
            n += 1
            continue
        if prev is not None and n >= min_run and (not runs or runs[-1] != prev):
            runs.append(prev)
        prev, n = v, 1
    return runs


def summarize_tracks(obj: pd.DataFrame, min_run: int = 3) -> pd.DataFrame:
    """궤적 1개 = 1행. 이벤트 코드, 길이, leftLine 변화 횟수 등.

    주의: leftLine 값(L01, L02…)은 차선 폴리라인 lineID나 목록 순서와 일치하지 않고,
    '실선구간 정상주행(n2)' 차량도 값이 여러 번 바뀐다. 즉 leftLine 변화 = 차로변경이 아니다.
    그래서 차로변경 정답으로 쓰지 않고 참고용 열(left_line_changes)로만 남긴다."""
    rows = []
    for (cid, tid), g in obj.groupby(["clip_id", "track_id"], sort=False):
        codes = g["code"][g["code"] != "n8"]
        lanes = _stable_sequence(g["left_line"].tolist(), min_run)
        rows.append({
            "clip_id": cid, "track_id": tid, "n_frames": len(g),
            "first_frame": int(g["frame"].min()), "last_frame": int(g["frame"].max()),
            "category": g["category"].mode().iat[0],
            "event_code": codes.mode().iat[0] if len(codes) else "n8",
            "event_frames": len(codes),
            "left_line_seq": "-".join(lanes),
            "left_line_changes": max(0, len(lanes) - 1),
        })
    return pd.DataFrame(rows)


def quality_report(obj: pd.DataFrame, tracks: pd.DataFrame) -> dict:
    """연결 품질 점검. 정답 ID가 없으므로 '이벤트 라벨의 연속성'으로 간접 평가한다.
    - event_single_track: 한 클립에서 같은 이벤트 코드의 행들이 하나의 궤적에 모였는가
      (an3 '동시 차로변경'처럼 이벤트 차량이 2대인 클립은 2개가 정상)
    - code_mix: 한 궤적 안에 서로 다른 이벤트 코드가 섞인 비율 (잘못 이어 붙인 흔적)
    - lane_jump: 한 프레임 사이에 leftLine 번호가 2 이상 바뀐 비율 (다른 차와 바뀐 흔적)"""
    ev = obj[obj["code"] != "n8"]
    per = ev.groupby(["clip_id", "code"])["track_id"].nunique()
    max_per_frame = ev.groupby(["clip_id", "code", "frame"]).size().groupby(level=[0, 1]).max()
    single = (per <= max_per_frame).mean()

    mix = ev.groupby(["clip_id", "track_id"])["code"].nunique()
    code_mix = (mix > 1).mean()

    num = pd.to_numeric(obj["left_line"].str.extract(r"(\d+)")[0], errors="coerce")
    o2 = obj.assign(ln=num).sort_values(["clip_id", "track_id", "frame"])
    jump = o2.groupby(["clip_id", "track_id"])["ln"].diff().abs()
    lane_jump = (jump >= 2).sum() / max(1, jump.notna().sum())

    return {
        "tracks": len(tracks),
        "tracks_per_clip(median)": float(tracks.groupby("clip_id").size().median()),
        "short_tracks(<5f)": float((tracks["n_frames"] < 5).mean()),
        "event_single_track": float(single),
        "event_code_mix": float(code_mix),
        "lane_jump_rate": float(lane_jump),
    }


def main() -> None:
    from .dataset import load_tables

    ap = argparse.ArgumentParser(description="라벨 bbox를 이어 GT 궤적 생성")
    ap.add_argument("cache_dir", help="dataset.py --export로 만든 폴더")
    ap.add_argument("--max-gap", type=int, default=LinkParams.max_gap)
    ap.add_argument("--max-cost", type=float, default=LinkParams.max_cost)
    ap.add_argument("--min-run", type=int, default=3, help="차로 유지로 인정할 최소 프레임 수")
    args = ap.parse_args()

    objects, _, _ = load_tables(args.cache_dir)
    p = LinkParams(max_gap=args.max_gap, max_cost=args.max_cost)
    print(f"연결 시작: 박스 {len(objects):,}개")
    obj = link_all(objects, p)
    tracks = summarize_tracks(obj, args.min_run)

    out = Path(args.cache_dir)
    obj.to_parquet(out / "objects_tracked.parquet", index=False)
    tracks.to_parquet(out / "tracks.parquet", index=False)

    print("\n[연결 품질]")
    for k, v in quality_report(obj, tracks).items():
        print(f"  {k:<24} {v:.3f}" if isinstance(v, float) else f"  {k:<24} {v}")
    ev = tracks[tracks["event_code"] != "n8"]
    print("\n[이벤트 궤적 길이(프레임) 중앙값]")
    print(ev.groupby("event_code")["n_frames"].median().astype(int).to_dict())
    print(f"\n저장: {out / 'objects_tracked.parquet'}, {out / 'tracks.parquet'}")


if __name__ == "__main__":
    main()
