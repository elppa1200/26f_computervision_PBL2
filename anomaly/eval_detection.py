"""YOLO(COCO) 차량 검출 성능 평가: AI Hub 국도 CCTV 이미지 + 라벨 박스.

1) 평가할 클립 고르기 (카메라·낮밤·날씨·시나리오 골고루)
    python -m anomaly.eval_detection select AVAILABLE.csv CACHE_DIR clips_selected.csv --n 150
    (AVAILABLE.csv = python -m anomaly.spanzip list VS.zip --save AVAILABLE.csv 결과)

2) 평가 실행 (이미지 폴더: IMAGES/클립ID/클립ID_0001.png)
    python -m anomaly.eval_detection run IMAGES CACHE_DIR OUT --model yolov8m.pt --imgsz 640 1280

평가 방식
- 라벨 박스(사람이 그린 정답)와 YOLO 박스를 IoU 0.5 이상이면 같은 차로 짝짓는다 (차종은 구분 안 함).
- 라벨에서 '가려짐(invisible)' 표시된 차는 '무시 영역': 찾아도 맞음 아님, 못 찾아도 놓침 아님.
- 지표: AP50(신뢰도 기준을 바꿔 가며 본 전체 성능), 신뢰도 0.1/0.25/0.5 에서 정밀도·재현율
- 나눠 보기: 박스 크기(=거리), 카메라, 낮/밤, 날씨, 해상도, 차종
- 추가로 ByteTrack 추적 결과(yolo_tracks.parquet)를 저장 → 노트북에서 이상주행 판정 비교에 사용
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

COCO_VEHICLES = [2, 5, 7]          # car, bus, truck (라벨에 이륜차가 없어 오토바이는 제외)
SIZE_BINS = [0, 20, 40, 80, 10_000]
SIZE_NAMES = ["아주 작음(<20px, 먼 차)", "작음(20~40px)", "중간(40~80px)", "큼(80px+, 가까운 차)"]


# ---------------------------------------------------------------------------
# 1) 클립 고르기
# ---------------------------------------------------------------------------
def clip_conditions(clips: pd.DataFrame) -> pd.DataFrame:
    c = clips.copy()
    c["cctv_id"] = c["cctv_id"].astype(str)
    hour = c["time"].astype(str).str[:2].astype(int)
    c["day_night"] = np.where(hour.between(7, 17), "낮", "밤/새벽")
    c["resolution"] = c["width"].astype(str) + "x" + c["height"].astype(str)
    return c


def select_clips(available: pd.DataFrame, clips: pd.DataFrame, n: int = 150, seed: int = 0) -> pd.DataFrame:
    """통째로 들어 있는 클립 중에서 고르게 뽑는다.
    카메라끼리 돌아가며 하나씩, 각 카메라 안에서는 낮밤×날씨×시나리오 묶음을 돌아가며 하나씩."""
    rng = np.random.default_rng(seed)
    ok = available[available["complete"].astype(str).str.lower() == "true"]["clip_id"]
    c = clip_conditions(clips[clips.clip_id.isin(ok)])

    def interleave(df: pd.DataFrame) -> list[str]:
        gs = [list(rng.permutation(g.clip_id.values))
              for _, g in df.groupby(["day_night", "weather_group", "scenario_code"])]
        rng.shuffle(gs)
        out = []
        while any(gs):
            for g in gs:
                if g:
                    out.append(g.pop())
        return out

    queues = [interleave(g) for _, g in c.groupby("cctv_id")]
    picked: list[str] = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop(0))
    return c[c.clip_id.isin(picked)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2) 짝짓기·지표
# ---------------------------------------------------------------------------
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def match_frame(gt: np.ndarray, ignore: np.ndarray, pred: np.ndarray, conf: np.ndarray, thr: float = 0.5):
    """신뢰도 높은 예측부터 가장 많이 겹치는 정답과 짝짓기 (COCO 방식).
    반환: pred_state (1=맞음, 0=틀림, -1=무시 영역), gt_best_conf (정답별 짝지어진 예측의 신뢰도, 없으면 0)"""
    order = np.argsort(-conf)
    ious = _iou(pred[order], gt)
    used = np.zeros(len(gt), bool)
    state = np.zeros(len(pred), int)
    gt_conf = np.zeros(len(gt))
    for k, pi in enumerate(order):
        if len(gt) == 0:
            break
        cand = np.where(~used & ~ignore, ious[k], -1)
        j = int(cand.argmax())
        if cand[j] >= thr:
            used[j] = True
            state[pi] = 1
            gt_conf[j] = conf[pi]
        elif (ious[k][ignore] >= thr).any():
            state[pi] = -1
    return state, gt_conf


def average_precision(conf: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """COCO 101점 보간 AP"""
    if n_gt == 0 or len(conf) == 0:
        return float("nan")
    o = np.argsort(-conf)
    ctp = np.cumsum(tp[o]); cfp = np.cumsum(1 - tp[o])
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.mean([prec[rec >= r].max() if (rec >= r).any() else 0 for r in np.linspace(0, 1, 101)]))


def summarize(gt_df: pd.DataFrame, pred_df: pd.DataFrame, thresholds=(0.1, 0.25, 0.5)) -> dict:
    """gt_df: 정답별 best_conf, ignore, 조건 열 / pred_df: 예측별 conf, state"""
    g = gt_df[~gt_df.ignore]
    p = pred_df[pred_df.state >= 0]
    out = {"정답 차량 수": int(len(g)), "AP50": round(average_precision(p.conf.values, p.state.values, len(g)), 4)}
    for t in thresholds:
        tp = int((p[p.conf >= t].state == 1).sum()); fp = int((p[p.conf >= t].state == 0).sum())
        fn = int((g.best_conf < t).sum())
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        out[f"신뢰도{t}"] = dict(정밀도=round(pr, 4), 재현율=round(rc, 4), F1=round(2 * pr * rc / max(pr + rc, 1e-9), 4))
    return out


def breakdown(gt_df: pd.DataFrame, pred_df: pd.DataFrame, col: str, t: float) -> pd.DataFrame:
    """조건별 재현율(정답 기준)과 정밀도(예측 기준, 크기별은 제외)"""
    g = gt_df[~gt_df.ignore]
    grp = g.assign(hit=g.best_conf >= t).groupby(col, observed=True).hit
    rec = pd.DataFrame({"정답수": grp.size(), "재현율": grp.mean()})
    if col in pred_df.columns:
        p = pred_df[(pred_df.state >= 0) & (pred_df.conf >= t)]
        rec["정밀도"] = p.groupby(col, observed=True).state.mean()
    return rec.round(3)


# ---------------------------------------------------------------------------
# 3) 실행
# ---------------------------------------------------------------------------
def _frame_paths(clip_dir: Path) -> list[tuple[int, Path]]:
    out = []
    for p in clip_dir.iterdir():
        if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            try:
                out.append((int(p.stem.rsplit("_", 1)[1]), p))
            except (IndexError, ValueError):
                pass
    return sorted(out)


def run(images: Path, cache: Path, out: Path, model_name: str, imgsz: int, device: str | None,
        do_track: bool = True, track_conf: float = 0.1) -> dict:
    from ultralytics import YOLO

    out.mkdir(parents=True, exist_ok=True)
    objects = pd.read_parquet(cache / "objects.parquet")
    clips = clip_conditions(pd.read_csv(cache / "clips.csv", dtype={"cctv_id": str}))
    clip_ids = sorted(d.name for d in images.iterdir() if d.is_dir() and d.name in set(clips.clip_id))
    if not clip_ids:
        raise SystemExit(f"이미지 폴더에서 라벨과 맞는 클립을 찾지 못함: {images}")
    model = YOLO(model_name)
    tag = f"{Path(model_name).stem}_{imgsz}"
    print(f"[{tag}] 클립 {len(clip_ids)}개 평가 시작", flush=True)

    gt_rows, pred_rows, track_rows = [], [], []
    t0, n_frames, infer_s = time.time(), 0, 0.0
    obj_by_clip = dict(tuple(objects[objects.clip_id.isin(clip_ids)].groupby("clip_id")))
    for ci, cid in enumerate(clip_ids):
        frames = _frame_paths(images / cid)
        lab = obj_by_clip.get(cid, objects.iloc[:0])
        lab_by_frame = dict(tuple(lab.groupby("frame")))
        # 검출: 낮은 신뢰도까지 모두 받아 AP 계산
        t1 = time.time()
        results = model.predict([str(p) for _, p in frames], conf=0.01, classes=COCO_VEHICLES,
                                imgsz=imgsz, device=device, verbose=False, stream=True)
        for (fno, _), r in zip(frames, results):
            b = r.boxes
            pred = b.xyxy.cpu().numpy() if b is not None else np.zeros((0, 4))
            conf = b.conf.cpu().numpy() if b is not None else np.zeros(0)
            g = lab_by_frame.get(fno)
            gt = g[["x1", "y1", "x2", "y2"]].to_numpy(float) if g is not None else np.zeros((0, 4))
            ign = g.invisible.to_numpy(bool) if g is not None else np.zeros(0, bool)
            state, gconf = match_frame(gt, ign, pred, conf)
            for k in range(len(gt)):
                gt_rows.append((cid, fno, gt[k, 3] - gt[k, 1], g.category.iloc[k], bool(ign[k]), gconf[k]))
            for k in range(len(pred)):
                pred_rows.append((cid, fno, float(conf[k]), int(state[k])))
            n_frames += 1
        infer_s += time.time() - t1
        # 추적: 실제 시스템과 같은 설정 (클립마다 추적기 새로 시작)
        if do_track:
            res = model.track([str(p) for _, p in frames], conf=track_conf, classes=COCO_VEHICLES, imgsz=imgsz,
                              device=device, tracker="bytetrack.yaml", persist=False, verbose=False, stream=True)
            for (fno, _), r in zip(frames, res):
                b = r.boxes
                if b is None or b.id is None:
                    continue
                for (x1, y1, x2, y2), tid, cf, cl in zip(b.xyxy.cpu().numpy(), b.id.cpu().numpy().astype(int),
                                                          b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                    track_rows.append((cid, fno, tid, x1, y1, x2, y2, float(cf), cl))
        if (ci + 1) % 10 == 0:
            print(f"  {ci + 1}/{len(clip_ids)} 클립, {n_frames} 프레임, {time.time() - t0:.0f}초", flush=True)

    cond = clips.set_index("clip_id")[["cctv_id", "day_night", "weather_group", "resolution", "scenario_code"]]
    gt_df = pd.DataFrame(gt_rows, columns=["clip_id", "frame", "box_h", "category", "ignore", "best_conf"]).join(cond, on="clip_id")
    gt_df["size"] = pd.cut(gt_df.box_h, SIZE_BINS, labels=SIZE_NAMES, right=False)
    pred_df = pd.DataFrame(pred_rows, columns=["clip_id", "frame", "conf", "state"]).join(cond, on="clip_id")

    res = {"모델": tag, "클립": len(clip_ids), "프레임": n_frames,
           "검출 속도(FPS)": round(n_frames / max(infer_s, 1e-9), 1), **summarize(gt_df, pred_df)}
    t = 0.25
    tables = {c: breakdown(gt_df, pred_df, c, t) for c in
              ["size", "cctv_id", "day_night", "weather_group", "resolution", "category"]}
    sub = out / tag
    sub.mkdir(exist_ok=True)
    (sub / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for c, tb in tables.items():
        tb.to_csv(sub / f"by_{c}.csv", encoding="utf-8-sig")
    gt_df.to_parquet(sub / "gt_matches.parquet")
    pred_df.to_parquet(sub / "pred_states.parquet")
    if do_track:
        pd.DataFrame(track_rows, columns=["clip_id", "frame", "track_id", "x1", "y1", "x2", "y2", "conf", "cls"]
                     ).to_parquet(sub / "yolo_tracks.parquet")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    with pd.option_context("display.width", 160):
        for c in ["size", "day_night", "cctv_id"]:
            print(f"\n[신뢰도 {t} 기준, {c}별]\n{tables[c].to_string()}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO 차량 검출 성능 평가 (AI Hub 국도 CCTV)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="평가할 클립 고르기")
    s.add_argument("available"); s.add_argument("cache_dir"); s.add_argument("out_csv")
    s.add_argument("--n", type=int, default=150); s.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run", help="평가 실행")
    r.add_argument("images"); r.add_argument("cache_dir"); r.add_argument("out_dir")
    r.add_argument("--model", nargs="+", default=["yolov8m.pt"])
    r.add_argument("--imgsz", nargs="+", type=int, default=[640])
    r.add_argument("--device", default=None)
    r.add_argument("--no-track", action="store_true")
    a = ap.parse_args()
    if a.cmd == "select":
        avail = pd.read_csv(a.available)
        clips = pd.read_csv(Path(a.cache_dir) / "clips.csv", dtype={"cctv_id": str})
        sel = select_clips(avail, clips, a.n, a.seed)
        sel.to_csv(a.out_csv, index=False, encoding="utf-8-sig")
        print(f"{len(sel)}개 클립 선택 → {a.out_csv}")
        for c in ["cctv_id", "day_night", "weather_group", "resolution", "scenario_code"]:
            print(f"  {c}: {sel[c].value_counts().to_dict()}")
    else:
        rows = []
        for m in a.model:
            for z in a.imgsz:
                res = run(Path(a.images), Path(a.cache_dir), Path(a.out_dir), m, z, a.device, not a.no_track)
                rows.append({"모델": res["모델"], "AP50": res["AP50"], "FPS": res["검출 속도(FPS)"],
                             **{f"{k} {kk}": vv for k, v in res.items() if k.startswith("신뢰도") for kk, vv in v.items()}})
        comp = pd.DataFrame(rows)
        comp.to_csv(Path(a.out_dir) / "comparison.csv", index=False, encoding="utf-8-sig")
        print("\n[모델·입력 크기 비교]\n" + comp.to_string(index=False))


if __name__ == "__main__":
    main()
