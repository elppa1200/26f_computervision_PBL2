"""다른 카메라 CCTV 장면에서 장애물 모델 헛검출(hard negative) 모으기.
시스템과 같은 방식: 구역을 잘라 640, 1280 두 크기로 검사, conf 0.3, dynamic/static 만."""
import sys, json, glob, os, random
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO
src, model_path, veh_path, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
EXCL = {"p01", "p02", "p03", "p05", "p09", "p10", "p17"}   # 최종 시험(104,105,123,003)·개발용(109,009,072) 카메라   # 개발용·최종 시험 카메라
out.mkdir(parents=True, exist_ok=True)
m, vm = YOLO(model_path), YOLO(veh_path)
HAZ = [0, 1]
wins = [(x, y) for y in (0, 180, 360) for x in (0, 320, 640)]
rows = []
clips = sorted(d for d in src.iterdir() if d.is_dir())
for ci, d in enumerate(clips):
    cam = d.name.split("_")[0]
    if cam in EXCL:
        continue
    fr = sorted(d.glob("*.jpg"))
    if not fr:
        continue
    for f in {fr[0], fr[len(fr) // 2]}:
        im = cv2.imread(str(f))
        if im is None:
            continue
        if im.shape[:2] != (720, 1280):       # 시스템 개발용 영상과 같은 1280 폭으로 맞춤
            im = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA)
        vr = vm.predict(im, classes=[2, 3, 5, 7], conf=0.15, imgsz=1280, device="cpu", verbose=False)[0]
        vb = vr.boxes.xyxy.tolist() if vr.boxes is not None else []
        crops = [im[y:y + 360, x:x + 640] for x, y in wins]
        for sz in (640, 1280):
            res = m.predict(crops, conf=0.3, imgsz=sz, classes=HAZ, device="cpu", verbose=False)
            for (x, y), r in zip(wins, res):
                if r.boxes is None:
                    continue
                for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    box = [b[0] + x, b[1] + y, b[2] + x, b[3] + y]
                    a = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
                    onv = max([max(0, min(box[2], v[2]) - max(box[0], v[0])) * max(0, min(box[3], v[3]) - max(box[1], v[1])) / a for v in vb] or [0])
                    rows.append(dict(clip=d.name, cam=cam, frame=f.name, sz=sz, win=[x, y], box=[round(v, 1) for v in box],
                                     cls=int(c), conf=round(float(s), 3), on_vehicle=round(onv, 2)))
    if ci % 20 == 0:
        print(ci, len(clips), len(rows), flush=True)
json.dump(rows, open(out / "fp.json", "w"))
print("done", len(rows))
