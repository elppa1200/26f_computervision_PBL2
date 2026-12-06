"""관문별 시험: 경보가 안 뜰 때 어느 단계에서 막혔는지 숫자로 나눠 본다.

팀 시스템(main 의 detect_system.py)은 두 관문을 통과해야 경보를 낸다.
    관문 1  이상주행 판정이 같은 자리에 2대 이상 쌓임  → 경보 구역(ROI) 생김
    관문 2  경보 구역 안에서 장애물 모델이 장애물을 찾음 → 경보
한 관문을 '정답'으로 대신 채워 넣고 다른 관문만 시험한다. 시스템 코드는 고치지 않고,
main 의 HotspotROIManager(경보 구역 관리)와 scan_roi(장애물 검사)를 그대로 불러 쓴다.

    python -m anomaly.stage_test VIDEOS RUNS --system SYSTEM_DIR [--device 0]

시험 세 가지
    [관문1] 실제 판정 → 경보 구역        RUNS/영상/events.csv 의 경보 구역 기록으로 셈 (다시 돌리지 않음)
                                         경보 구역이 장애물을 덮은 적 있나 = 장애물 모델이 완벽했다면 맞았을 영상
    [관문2] 정답 이상주행 → 경보 구역 → 실제 장애물 모델
                                         이상주행 판정이 완벽했다면 경보가 맞게 떴을까
    [상한]  정답 이상주행 → 경보 구역 → 완벽한 장애물 판정
                                         두 모델이 다 완벽해도 경보 구역이 장애물 자리에 생기나 (구역 잡는 규칙 점검)

만드는 것 (RUNS 아래)
    stage_test.json      관문별 요약
    stage_videos.csv     영상별 결과
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .make_testset import _hits_obstacle as _hits


def _inside(roi, pt) -> bool:
    x1, y1, x2, y2 = roi
    return x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2


def _obstacle_center(gt: dict):
    ob = gt["obstacle"]
    if not (ob.get("present") and ob.get("box")):
        return None
    b = ob["box"]
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _gt_events(gt: dict, objs: pd.DataFrame) -> dict[int, list[tuple[str, float, float]]]:
    """정답 이상주행 차를, 이상주행 구간 동안 매 프레임 '판정'으로 넣는다 (차로 위반 모델이 매 프레임 넣는 방식과 같게).
    위치는 시스템과 같게 박스 아래 가운데."""
    by_frame: dict[int, list] = {}
    for e in gt["abnormal_events"]:
        key = f"{e['clip_id']}#{e['obj_id']}"
        o = objs[(objs.vid_obj == key) & (objs.vframe >= e["start"]) & (objs.vframe <= e["end"])]
        for r in o.itertuples():
            by_frame.setdefault(int(r.vframe), []).append((key, (r.x1 + r.x2) / 2.0, float(r.y2)))
    return by_frame


_NOW_BOXES: list = []
_NOW_FRAME: list = [0, 10.0]
_MASK_SEGS: list = []                                         # 지금 영상의 바닥 표시 가림 구간


def replay(gt: dict, objs: pd.DataFrame, sysmod, a, obs=None, video: Path | None = None,
           alerts_out: list | None = None) -> dict:
    """정답 이상주행으로 경보 구역 관리자를 돌린다. obs=None 이면 '완벽한 장애물 판정'(구역이 장애물을 덮으면 찾았다고 봄)."""
    fps, (W, H), n = gt["fps"], gt["size"], gt["n_frames"]
    rows, cols = (int(v) for v in a.grid.lower().split("x"))
    mgr = sysmod.HotspotROIManager(rows, cols, a.window * fps, a.min_vehicles, a.cooldown * fps, a.hold * fps,
                                   a.roi_scan_sec * fps, a.pad, a.roi_radius)
    ev = _gt_events(gt, objs)
    oc = _obstacle_center(gt)
    cap = None
    if obs is not None:
        import cv2
        cap = cv2.VideoCapture(str(video))
    n_roi, roi_cover, alerts = 0, False, []
    vb = objs.groupby("vframe")[["x1", "y1", "x2", "y2"]].apply(lambda d: d.values.tolist()).to_dict() if obs is not None else {}
    seen_roi: set[tuple[int, int]] = set()
    for f in range(n):
        frame = None
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        _NOW_FRAME[:] = [f, fps]
        _NOW_BOXES[:] = vb.get(f, [])                         # 이 프레임의 차 상자 (차 위 장애물 거르기용)
        for vid, x, y in ev.get(f, []):
            mgr.add_event(f, vid, x, y, W, H)
        scans, _ = mgr.step(f, W, H, a.roi_scan_stride)
        for cl, roi in scans:
            if (cl.cid, cl.scan_until) not in seen_roi:
                seen_roi.add((cl.cid, cl.scan_until))
                n_roi += 1
            if oc is not None and _inside(roi, oc):
                roi_cover = True
            if obs is None:
                found = [{"name": "ideal", "box": gt["obstacle"]["box"]}] if oc is not None and _inside(roi, oc) else []
            else:
                model, ids = obs
                found = sysmod.scan_roi(model, frame, roi, ids, a.obstacle_conf, a.device)
            if found:
                mgr.confirm_hazard(cl, f, found)
                alerts.append({"frame": f, "roi_box": list(roi), "obstacles": found})
    if cap is not None:
        cap.release()
    if alerts_out is not None:
        alerts_out.extend(alerts)
    roi_hit = oc is not None and any(_inside(al["roi_box"], oc) for al in alerts)
    obj_hit = oc is not None and any(_hits(o["box"], gt["obstacle"]["box"]) for al in alerts for o in al["obstacles"])
    n_obj = sum(len(al["obstacles"]) for al in alerts)
    n_obj_hit = sum(_hits(o["box"], gt["obstacle"]["box"]) for al in alerts for o in al["obstacles"]) if oc else 0
    return dict(경보구역수=n_roi, 구역이장애물덮음=roi_cover, 경보수=len(alerts),
                구역기준맞음=roi_hit, 맞음=obj_hit, 엉뚱한경보=len(alerts) > 0 and not obj_hit,
                찾은물체수=n_obj, 그중진짜장애물=int(n_obj_hit))


def gate1(gt: dict, run: Path) -> dict | None:
    """실제 시스템 결과(events.csv)에서 경보 구역 기록을 읽는다. pass = 구역은 생겼는데 장애물 못 찾음, hazard = 경보."""
    ep = run / "events.csv"
    if not ep.exists():
        return None
    oc = _obstacle_center(gt)
    rois = []
    with open(ep, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r.get("roi_box"):
                rois.append((int(r["frame"]), tuple(float(v) for v in r["roi_box"].split())))
    mp = run / "motion_events.csv"
    n_motion = len(pd.read_csv(mp)) if mp.exists() else 0
    uniq = {r for r in rois}
    return dict(모션판정수=n_motion, 경보구역기록=len(uniq),
                구역이장애물덮음=oc is not None and any(_inside(roi, oc) for _, roi in uniq))


def _rate(s: pd.Series) -> float:
    return round(float(s.mean()), 3) if len(s) else float("nan")


def _f1(tp, fp, fn):
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(TP=tp, FP=fp, FN=fn, 정밀도=round(p, 3), 재현율=round(r, 3), F1=round(2 * p * r / max(p + r, 1e-9), 3))


def summarize(df: pd.DataFrame, prefix: str) -> dict:
    hasob = df.장애물
    tp = int((hasob & df[f"{prefix}_맞음"]).sum())
    fn = int((hasob & ~df[f"{prefix}_맞음"]).sum())
    fp = int((~hasob & (df[f"{prefix}_경보수"] > 0)).sum() + (hasob & df[f"{prefix}_엉뚱한경보"]).sum())
    out = _f1(tp, fp, fn)
    out["경보 구역이 생긴 영상 비율"] = _rate(df[f"{prefix}_경보구역수"] > 0)
    out["장애물 있는 영상 중 구역이 장애물을 덮은 비율"] = _rate(df.loc[hasob, f"{prefix}_구역이장애물덮음"])
    out["장애물 없는 영상(B)에 경보 뜬 비율"] = _rate(df.loc[~hasob, f"{prefix}_경보수"] > 0)
    out["(느슨한 기준) 구역 안에 장애물만 있으면 맞음으로 본 장애물 영상 비율"] = _rate(df.loc[hasob, f"{prefix}_구역기준맞음"])
    n, h = int(df[f"{prefix}_찾은물체수"].sum()), int(df[f"{prefix}_그중진짜장애물"].sum())
    out["장애물 모델이 찾은 물체 수 / 그중 진짜 장애물"] = f"{n} / {h}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="관문별 시험 (어느 단계에서 경보가 막히는지)")
    ap.add_argument("videos", help="시험 영상 폴더 (영상ID.mp4, .json, _objects.parquet)")
    ap.add_argument("runs", help="시스템 실행 결과 폴더 (영상ID/events.csv ...). 결과도 여기 저장")
    ap.add_argument("--system", required=True, help="main 을 받은 폴더 (detect_system.py, obstacle_best.pt)")
    ap.add_argument("--device", default="cpu")
    # 아래 기본값은 main detect_system.py 기본값과 같게 (+ 팀 시험 설정 --min-vehicles 2)
    ap.add_argument("--min-vehicles", type=int, default=2)
    ap.add_argument("--grid", default="4x6")
    ap.add_argument("--window", type=float, default=5.0)
    ap.add_argument("--cooldown", type=float, default=3.0)
    ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--pad", type=float, default=0.5)
    ap.add_argument("--roi-radius", type=float, default=0.0)
    ap.add_argument("--roi-scan-sec", type=float, default=1.5)
    ap.add_argument("--roi-scan-stride", type=int, default=3)
    ap.add_argument("--obstacle-conf", type=float, default=0.3)
    ap.add_argument("--obstacle-classes", default=None)
    ap.add_argument("--obstacle-imgsz", default=None, help="system_lane 과 같게 (anomaly/obstacle_zoom.py)")
    ap.add_argument("--drop-on-vehicles", action="store_true", help="system_lane 과 같게 (anomaly/obstacle_zoom.py)")
    ap.add_argument("--obstacle-persist", type=int, default=1, help="system_lane 과 같게 (anomaly/obstacle_zoom.py)")
    ap.add_argument("--obstacle-persist-sec", type=float, default=1.5)
    ap.add_argument("--recheck-vehicles", action="store_true", help="system_lane 과 같게 (anomaly/obstacle_zoom.py)")
    ap.add_argument("--static-mask", default=None, help="AUTO = 영상마다 VIDEOS/영상ID_mask.json (anomaly/static_mask.py)")
    ap.add_argument("--obstacle-model", default=None, help="장애물 모델 .pt (기본: main 의 obstacle_best.pt)")
    ap.add_argument("--tracker", default=None, help="system_lane 과 같게 받기만 함 (관문 시험은 실행 결과·정답을 다시 읽어서 안 씀)")
    ap.add_argument("--only", default=None, help="이 글자로 시작하는 영상만 (시험용)")
    a = ap.parse_args()
    videos, runs, system = Path(a.videos), Path(a.runs), Path(a.system).resolve()

    sys.path.insert(0, str(system))
    import detect_system as sysmod                        # main 코드 그대로 불러옴
    from ultralytics import YOLO
    obs_model = YOLO(a.obstacle_model or str(system / "obstacle_best.pt"))
    if a.obstacle_imgsz or a.drop_on_vehicles or a.obstacle_persist > 1 or a.recheck_vehicles or a.static_mask:
        from .obstacle_zoom import make_scan_roi
        vmodel = YOLO(str(system / "yolov8m.pt")) if a.recheck_vehicles else None
        sysmod.scan_roi = make_scan_roi(a.obstacle_imgsz, (lambda: _NOW_BOXES) if a.drop_on_vehicles else None,
                                        persist=a.obstacle_persist, now=lambda: tuple(_NOW_FRAME), persist_sec=a.obstacle_persist_sec,
                                        vehicle_model=vmodel,
                                        static_mask=(lambda: __import__("anomaly.static_mask", fromlist=["x"]).boxes_at(_MASK_SEGS, _NOW_FRAME[0])) if a.static_mask else None)
        print("장애물 검사 변경: 입력 크기", a.obstacle_imgsz or "그대로", "| 차 위 장애물 버림" if a.drop_on_vehicles else "",
              f"| 같은 자리 {a.obstacle_persist}번 이상" if a.obstacle_persist > 1 else "", "| 둘레 차 다시 보기" if a.recheck_vehicles else "", "| 바닥 표시 가림" if a.static_mask else "")
    ids = sysmod.pick_class_ids(obs_model.names, a.obstacle_classes, exclude=sysmod.IGNORE_OBSTACLE_KW)
    print("장애물 모델 위험 클래스:", [obs_model.names[i] for i in sorted(ids)])

    rows = []
    for gp in sorted(videos.glob("*.json")):
        gt = json.loads(gp.read_text(encoding="utf-8"))
        if "video_id" not in gt or (a.only and not gt["video_id"].startswith(a.only)):
            continue
        vid = gt["video_id"]
        objs = pd.read_parquet(videos / f"{vid}_objects.parquet")
        if a.static_mask:
            from .static_mask import load
            mp = videos / f"{vid}_mask.json" if a.static_mask == "AUTO" else Path(a.static_mask)
            _MASK_SEGS[:] = load(mp) if mp.exists() else []
        row = dict(video_id=vid, type=gt["type"], 장애물=_obstacle_center(gt) is not None,
                   정답이상주행차=len(gt["abnormal_events"]))
        g1 = gate1(gt, runs / vid)
        if g1:
            row.update({f"관문1_{k}": v for k, v in g1.items()})
        row.update({f"상한_{k}": v for k, v in replay(gt, objs, sysmod, a).items()})
        row.update({f"관문2_{k}": v for k, v in replay(gt, objs, sysmod, a, (obs_model, ids), videos / f"{vid}.mp4").items()})
        rows.append(row)
        print(f"{vid}: 관문1 구역 {row.get('관문1_경보구역기록', '-')} | 상한 구역 {row['상한_경보구역수']}·맞음 {row['상한_맞음']}"
              f" | 관문2 경보 {row['관문2_경보수']}·맞음 {row['관문2_맞음']}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(runs / "stage_videos.csv", index=False, encoding="utf-8-sig")
    res = {}
    if "관문1_경보구역기록" in df:
        hasob = df.장애물
        res["관문1: 실제 이상주행 판정 → 경보 구역"] = {
            "모션 판정 수(전체)": int(df.관문1_모션판정수.sum()),
            "경보 구역이 생긴 영상 비율": _rate(df.관문1_경보구역기록 > 0),
            "장애물 있는 영상 중 구역이 장애물을 덮은 비율 (장애물 모델이 완벽했다면 맞았을 영상)":
                _rate(df.loc[hasob, "관문1_구역이장애물덮음"]),
        }
    res["상한: 정답 이상주행 + 완벽한 장애물 판정"] = summarize(df, "상한")
    res["관문2: 정답 이상주행 + 실제 장애물 모델"] = summarize(df, "관문2")
    (runs / "stage_test.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("저장:", runs / "stage_test.json", runs / "stage_videos.csv")


if __name__ == "__main__":
    main()
