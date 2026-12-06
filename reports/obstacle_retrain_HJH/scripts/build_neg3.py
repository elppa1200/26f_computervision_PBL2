"""2차 '장애물 아님' 사진: v2 모델이 conf 0.15 이상으로 잘못 잡은 자리 + 무작위 구역(세 가지 확대 배율).
라바콘처럼 보이는(주황색 세로) 검출이 든 구역은 버린다.  사용: build_neg3.py W tag frames_dir day_filter"""
import sys, json, random
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO
W = Path(sys.argv[1]); tag, src, day = sys.argv[2], Path(sys.argv[3]), sys.argv[4]
random.seed(5); m = YOLO(str(W / "dl/obstacle_cctv_v2.pt"))
hold = set(json.load(open(W / "neg/split.json"))["holdout_clips"])
clips = sorted(d for d in src.iterdir() if d.is_dir() and (day == "all" or d.name.split("_")[1] == day) and d.name not in hold)
if tag == "p10": cut = int(len(clips) * 0.8); hold10 = clips[cut:]; clips = clips[:cut]; json.dump([c.name for c in hold10], open(W / "neg3_p10_holdout_clips.json", "w"))
out = W / f"neg3_{tag}"; out.mkdir(exist_ok=True)
SC = {640: (640, 360), 426: (426, 240), 214: (214, 120)}
def orange(im, b):
    p = im[max(0, int(b[1])):int(b[3]), max(0, int(b[0])):int(b[2])]
    if p.size == 0: return 0
    h = cv2.cvtColor(p, cv2.COLOR_BGR2HSV); return float((((h[..., 0] < 20) | (h[..., 0] > 168)) & (h[..., 1] > 70) & (h[..., 2] > 90)).mean())
def conelike(im, b): return orange(im, b) > 0.08 and (b[3] - b[1]) > 0.8 * (b[2] - b[0])
wins = [(x, y) for y in (0, 180, 360) for x in (0, 320, 640)]; meta = []
for ci, d in enumerate(clips):
    fr = sorted(d.glob("*.jpg"))
    for f in {fr[len(fr) // 4], fr[3 * len(fr) // 4]} if len(fr) >= 4 else fr[:1]:
        im = cv2.resize(cv2.imread(str(f)), (1280, 720), interpolation=cv2.INTER_AREA); dets = []
        for sz in (640, 1280):
            for (x, y), r in zip(wins, m.predict([im[y:y + 360, x:x + 640] for x, y in wins], conf=0.1, imgsz=sz, classes=[0, 1], device="cpu", verbose=False)):
                for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()): dets.append(([b[0] + x, b[1] + y, b[2] + x, b[3] + y], s))
        cones = [b for b, s in dets if conelike(im, b)]
        cand = []; used = []
        for b, s in sorted(dets, key=lambda t: -t[1]):
            if s < 0.15 or conelike(im, b): continue
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if any(abs(cx - u[0]) < 60 and abs(cy - u[1]) < 40 for u in used) or len(used) >= 4: continue
            used.append((cx, cy)); cand.append((cx, cy, random.choice([640, 426, 214]), "fp"))
        for _ in range(2): cand.append((random.uniform(100, 1180), random.uniform(150, 650), random.choice([426, 214, 214]), "rand"))
        for k, (cx, cy, key, kind) in enumerate(cand):
            w, h = SC[key]; x0 = int(np.clip(cx - w * random.uniform(0.3, 0.7), 0, 1280 - w)); y0 = int(np.clip(cy - h * random.uniform(0.3, 0.7), 0, 720 - h))
            if any(c[2] > x0 and c[0] < x0 + w and c[3] > y0 and c[1] < y0 + h for c in cones): continue
            name = f"neg3_{tag}_{d.name}_{f.stem[-4:]}_{key}_{k}.jpg"
            cv2.imwrite(str(out / name), cv2.resize(im[y0:y0 + h, x0:x0 + w], (640, 360), interpolation=cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 90]); meta.append(dict(name=name, kind=kind, key=key))
    if ci % 40 == 0: print(tag, ci, len(clips), len(meta), flush=True)
json.dump(meta, open(out / "meta.json", "w")); print("NEG3_DONE", tag, len(meta), sum(1 for x in meta if x["kind"] == "fp"))
