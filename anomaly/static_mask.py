"""바닥 표시 가리기: 평소(장애물 없는) 화면에서 장애물 모델이 '늘 같은 자리'에 잡는 것을 미리 찾아 가린다.

왜 (박인범 제안)
  도로에 칠한 글자·차선 조각을 장애물 모델이 장애물로 잘못 잡는다. 이런 것은 움직이지 않아서
  '같은 자리에서 2번 이상 잡혀야 인정'(obstacle_zoom.py 3번)을 그대로 통과한다.
  카메라가 고정이면 바닥 표시는 늘 같은 화면 위치에 있으므로, 설치할 때 평소 화면을 검사해서
  계속 잡히는 자리를 기록해 두고, 운영 중에는 그 자리에 나온 장애물 후보를 버린다.

만드는 법
  평소 화면 클립 여러 개에서 프레임 몇 장씩을 경보 구역 검사와 같은 설정(확대 640+1280, 같은 신뢰도·종류)으로
  화면 전체를 두 가지 크기 조각(경보 구역 기본 크기 폭 1/3·높이 1/2, 넓은 구역 폭 1/2·높이 2/3)으로 잘라 검사한다.
  같은 자리(상자 크기 또는 10px 안)에 서로 다른 평소 클립 2개 이상에서 잡힌 곳(클립이 하나뿐이면 2 프레임 이상)을
  '고정된 헛검출 자리'로 보고 상자를 25% 넓혀 가림 영역으로 저장한다.
  운영 중에는 장애물 후보의 가운데가 가림 영역 안이면 버린다.
  (첫 기준 '2클립 이상 + 프레임 20% 이상'은 개발용에서 효과 없음: 노면 헛검출이 늘 잡히지 않고 자르는 위치·프레임에 따라
   가끔만 잡혀서. 평소 빈 도로에서 서로 다른 녹화 2번에 같은 자리가 잡히면 고정된 것으로 봄)
  (2차 기준에서 고친 점: 평소 클립을 지나가던 차를 장애물 모델이 잡은 것까지 '같은 자리'로 모여서 가림 상자가
   차선 하나만큼 커지고 진짜 라바콘까지 가렸다. 그래서 같은 프레임을 차 검출 모델(main 의 yolov8m)로도 보고
   차 상자와 절반 이상 겹친 검출은 빼며 (운영 중에는 차 위 후보를 이미 따로 거르므로 가릴 필요가 없음),
   가림 상자는 모인 상자들을 모두 합친 크기 대신 가운데값 크기로 한다)

    # 설치할 때: 평소 화면(사진 폴더 여러 개 또는 영상)으로 가림 영역 만들기
    python -m anomaly.static_mask build OUT.json --model obstacle_cctv.pt --classes dynamic_obstacle,static_obstacle SRC1 SRC2 ...
    # 시험 영상용: 영상의 클립마다 화면이 거의 같은 '안 쓴' 클립을 골라 구간별 가림 영역 (영상ID_mask.json)
    python -m anomaly.static_mask testset VIDEOS IMAGES PLAN.csv --model obstacle_cctv.pt --classes dynamic_obstacle,static_obstacle

파일 형식: {"segments": [{"start": 프레임, "boxes": [[x1, y1, x2, y2], ...]}, ...]} (차선 설정과 같은 구간 방식)
주의: 진짜 장애물이 마침 바닥 표시 위에 놓이면 함께 가려진다 (발표 때 밝힐 한계).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MIN_CLIPS, MIN_RATE, GROW = 2, 0.0, 0.25
CAR_CONF, ON_CAR, CAR_IMGSZ = 0.25, 0.5, 1280                # 차 위 검출 빼기: 차 신뢰도, 겹침 비율, 차 검출 입력 크기
VEHICLE_CLASSES = [2, 3, 5, 7]                               # COCO: car, motorcycle, bus, truck (main 과 같음)
TILES = ((3, 2), (2, 1.5))                                   # 조각 크기 = (폭/a, 높이/b)


def _frames_of(src: Path, n: int):
    """사진 폴더 또는 영상에서 고르게 n 장."""
    import cv2
    if src.is_dir():
        fs = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        pick = [fs[int(i)] for i in np.linspace(0, len(fs) - 1, min(n, len(fs)))] if fs else []
        return [cv2.imread(str(p)) for p in pick]
    cap = cv2.VideoCapture(str(src))
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, max(0, tot - 1), min(n, max(1, tot))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            out.append(fr)
    return out


def scan_frame(model, frame, hazard_ids, conf, device="cpu", sizes=(640, 1280)) -> list[tuple]:
    """화면 전체를 경보 구역 크기 조각(TILES)으로 반씩 겹쳐 잘라 검사."""
    H, W = frame.shape[:2]
    out = []
    for a_, b_ in TILES:
        tw, th = int(W / a_), int(H / b_)
        for y in range(0, H - th + 1, th // 2):
            for x in range(0, W - tw + 1, tw // 2):
                crop = frame[y:y + th, x:x + tw]
                for sz in sizes:
                    r = model.predict(crop, conf=conf, imgsz=sz, device=device, verbose=False)[0]
                    for (a, b, c, d), k in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist()):
                        if k in hazard_ids:
                            out.append((a + x, b + y, c + x, d + y))
    return out


def scan_cars(vmodel, frame, device="cpu") -> list[tuple]:
    r = vmodel.predict(frame, classes=VEHICLE_CLASSES, conf=CAR_CONF, imgsz=CAR_IMGSZ, device=device, verbose=False)[0]
    return [tuple(b) for b in r.boxes.xyxy.tolist()]


def _on_car(b, cars) -> bool:
    area = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    for c in cars:
        iw, ih = min(b[2], c[2]) - max(b[0], c[0]), min(b[3], c[3]) - max(b[1], c[1])
        if iw > 0 and ih > 0 and iw * ih / area >= ON_CAR:
            return True
    return False


def build(sources, model, hazard_ids, conf=0.3, n_frames=6, device="cpu", cache: dict | None = None,
          vmodel=None, car_cache: dict | None = None) -> list[list[int]]:
    """평소 화면 소스 여러 개 → 가림 상자 목록. vmodel(또는 car_cache)이 있으면 차 위 검출은 뺀다."""
    dets = []                                              # (소스 번호, 프레임 번호, 상자)
    n_total = 0
    for si, src in enumerate(sources):
        key = str(src)
        if cache is not None and key in cache:
            per = cache[key]
        else:
            per = [scan_frame(model, fr, hazard_ids, conf, device) for fr in _frames_of(Path(src), n_frames)]
            if cache is not None:
                cache[key] = per
        cars = None
        if car_cache is not None and key in car_cache:
            cars = car_cache[key]
        elif vmodel is not None:
            cars = [scan_cars(vmodel, fr, device) for fr in _frames_of(Path(src), n_frames)]
            if car_cache is not None:
                car_cache[key] = cars
        for fi, boxes in enumerate(per):
            dets += [(si, n_total + fi, b) for b in boxes if cars is None or not _on_car(b, cars[fi])]
        n_total += len(per)
    clusters: list[dict] = []
    for si, fi, b in dets:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        rad = max(10.0, b[2] - b[0], b[3] - b[1])
        for c in clusters:
            if abs(c["cx"] - cx) <= rad and abs(c["cy"] - cy) <= rad:
                c["src"].add(si); c["fr"].add(fi); c["boxes"].append(b)
                break
        else:
            clusters.append(dict(cx=cx, cy=cy, src={si}, fr={fi}, boxes=[b]))
    out = []
    for c in clusters:
        ok = len(c["src"]) >= MIN_CLIPS if len(sources) >= MIN_CLIPS else len(c["fr"]) >= 2
        if ok and len(c["fr"]) >= MIN_RATE * max(1, n_total):
            x1, y1, x2, y2 = np.median(np.array(c["boxes"], dtype=float), 0)   # 가운데값 크기
            gx, gy = (x2 - x1) * GROW, (y2 - y1) * GROW
            out.append([int(x1 - gx), int(y1 - gy), int(x2 + gx), int(y2 + gy)])
    return out


def load(path) -> list[dict]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    segs = cfg["segments"] if "segments" in cfg else [dict(cfg, start=0)]
    return sorted(segs, key=lambda s: s["start"])


def boxes_at(segs: list[dict], frame_idx: int) -> list:
    cur = []
    for s in segs:
        if s["start"] <= frame_idx:
            cur = s["boxes"]
    return cur


def masked(box, mask_boxes) -> bool:
    """장애물 후보 가운데가 가림 영역 안이면 True."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(m[0] <= cx <= m[2] and m[1] <= cy <= m[3] for m in mask_boxes)


def _thumb(d: Path):
    import cv2
    fs = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    ims = [cv2.imread(str(p), 0) for p in fs[::max(1, len(fs) // 5)][:5]]
    m = np.median(np.stack([cv2.resize(i, (96, 54)) for i in ims]), 0).astype(np.float32)
    return (m - m.mean()) / (m.std() + 1e-6), ims[0].shape


def _scan_clip(task):
    """(클립 폴더, 모델 경로, 종류 번호, 신뢰도, 프레임 수) → 프레임별 상자 목록 (병렬용)."""
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    src, model_path, ids, conf, n = task
    m = YOLO(model_path)
    return str(src), [scan_frame(m, fr, set(ids), conf) for fr in _frames_of(Path(src), n)]


def _scan_clip_cars(task):
    """(클립 폴더, 차 모델 경로, 프레임 수) → 프레임별 차 상자 목록 (병렬용)."""
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    src, vpath, n = task
    m = YOLO(vpath)
    return str(src), [scan_cars(m, fr) for fr in _frames_of(Path(src), n)]


def testset(videos: Path, images: Path, plan_csv: Path, model, hazard_ids, conf=0.3, sim=0.9, k=4, device="cpu",
            model_path: str | None = None, n_frames: int = 6, workers: int = 4, vehicle_model: str | None = None) -> None:
    """시험 영상마다, 영상에 쓴 클립과 화면이 거의 같고(유사도 sim 이상) 시험 영상에는 안 쓴 클립 k 개로 구간별 가림 영역."""
    import pandas as pd
    plan = pd.read_csv(plan_csv)
    used = set(plan.clip_id)
    thumbs: dict[str, tuple] = {}

    def th(c):
        if c not in thumbs:
            thumbs[c] = _thumb(images / c)
        return thumbs[c]

    all_clips = [p.name for p in images.iterdir() if p.is_dir()]
    jobs = []                                              # (영상ID, gt, [(구간 시작, 고른 클립들)])
    for gp in sorted(videos.glob("*.json")):
        gt = json.loads(gp.read_text(encoding="utf-8"))
        if "video_id" not in gt or gp.stem.endswith(("_lanes", "_mask")):
            continue
        picks = []
        for ci in gt["clips"]:
            cid = ci["clip_id"]
            t, shape = th(cid)
            cands = [c for c in all_clips if c[:3] == cid[:3] and c not in used]
            scored = sorted(((float((t * th(c)[0]).mean()), c) for c in cands if th(c)[1] == shape), reverse=True)
            picks.append((ci["start"], [c for s, c in scored if s >= sim][:k]))
        jobs.append((gt, picks))
    # 평소 클립 검사 (디스크에 저장해 두고 다시 쓰기)
    cache_path = videos / "_mask_scan_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    need = sorted({str(images / c) for _, picks in jobs for _, cl in picks for c in cl} - set(cache))
    print(f"평소 클립 {len(need)}개 검사 (이미 한 것 {len(cache)}개)", flush=True)
    if need:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for i, (src, per) in enumerate(pool.imap_unordered(
                    _scan_clip, [(n, model_path, sorted(hazard_ids), conf, n_frames) for n in need]), 1):
                cache[src] = per
                cache_path.write_text(json.dumps(cache), encoding="utf-8")
                print(f"  {i}/{len(need)}", flush=True)
    car_cache = None
    if vehicle_model:                                     # 같은 프레임의 차 상자 (따로 저장)
        car_path = videos / "_mask_car_cache.json"
        car_cache = json.loads(car_path.read_text(encoding="utf-8")) if car_path.exists() else {}
        need = sorted({str(images / c) for _, picks in jobs for _, cl in picks for c in cl} - set(car_cache))
        print(f"평소 클립 {len(need)}개 차 검사 (이미 한 것 {len(car_cache)}개)", flush=True)
        if need:
            from multiprocessing import Pool
            with Pool(workers) as pool:
                for i, (src, per) in enumerate(pool.imap_unordered(_scan_clip_cars, [(n, vehicle_model, n_frames) for n in need]), 1):
                    car_cache[src] = per
                    car_path.write_text(json.dumps(car_cache), encoding="utf-8")
                    print(f"  차 {i}/{len(need)}", flush=True)
    for gt, picks in jobs:
        segs = []
        for start, pick in picks:
            boxes = build([images / c for c in pick], model, hazard_ids, conf, cache=cache, car_cache=car_cache) if pick else []
            segs.append(dict(start=start, boxes=boxes, calib_clips=pick))
        (videos / f"{gt['video_id']}_mask.json").write_text(json.dumps(dict(segments=segs), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{gt['video_id']}: 구간 {len(segs)}개, 가림 상자 {[len(s['boxes']) for s in segs]}, 평소 클립 {[len(s['calib_clips']) for s in segs]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("out"); b.add_argument("sources", nargs="+")
    t = sub.add_parser("testset"); t.add_argument("videos"); t.add_argument("images"); t.add_argument("plan")
    for p in (b, t):
        p.add_argument("--model", required=True); p.add_argument("--classes", default=None)
        p.add_argument("--conf", type=float, default=0.3); p.add_argument("--device", default="cpu")
        p.add_argument("--vehicle-model", default=None, help="차 검출 모델(main 의 yolov8m.pt). 주면 차 위 검출은 가림에서 뺀다")
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(a.model)
    names = a.classes.split(",") if a.classes else list(m.names.values())
    ids = {k for k, v in m.names.items() if v in names}
    if a.cmd == "build":
        vm = YOLO(a.vehicle_model) if a.vehicle_model else None
        boxes = build(a.sources, m, ids, a.conf, device=a.device, vmodel=vm)
        Path(a.out).write_text(json.dumps(dict(segments=[dict(start=0, boxes=boxes)]), indent=1), encoding="utf-8")
        print("가림 상자", len(boxes), "→", a.out)
    else:
        testset(Path(a.videos), Path(a.images), Path(a.plan), m, ids, a.conf, device=a.device, model_path=a.model,
                vehicle_model=a.vehicle_model)


if __name__ == "__main__":
    main()
