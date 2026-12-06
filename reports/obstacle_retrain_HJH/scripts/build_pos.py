"""CCTV 화면(p08, 12/8)에 AI Hub 178 장애물 조각을 붙여 정답 있는 학습 사진 만들기.
위치·크기: 같은 클립에서 차가 지나간 자리(차 상자 아래 가운데)와 그 차 폭을 기준으로.
사용: build_pos.py W yolov8m.pt train|holdout"""
import sys, json, random, glob
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO
W = Path(sys.argv[1]); vm = YOLO(sys.argv[2]); mode = sys.argv[3]
random.seed(7 if mode == "train" else 11); np.random.seed(7 if mode == "train" else 11)
hold = set(json.load(open(W / "neg/split.json"))["holdout_clips"])
clips = sorted(d for d in (W / "cctv_z05").iterdir() if d.is_dir() and d.name.split("_")[1] == "20221208" and ((d.name in hold) == (mode == "holdout")))
src = "train" if mode == "train" else "val"          # 붙일 장애물 조각: 학습용은 학습 사진에서, 보류 평가는 검증 사진에서
objs = []
for lf in sorted(glob.glob(str(W / f"yolo/labels/{src}/o_*.txt"))):
    rows = [l.split() for l in open(lf).read().splitlines() if l.strip()]
    for r in rows:
        c, cx, cy, bw, bh = int(r[0]), *map(float, r[1:5])
        if c not in (0, 1): continue
        w, h = bw * 640, bh * 360; x1, y1 = cx * 640 - w / 2, cy * 360 - h / 2
        if h < 26 or w < 12 or h > 150 or x1 < 6 or y1 < 6 or x1 + w > 634 or y1 + h > 354: continue
        objs.append((Path(lf).stem, c, x1, y1, w, h))
random.shuffle(objs); objs = [o for o in objs if o[1] == 1][:1600] + [o for o in objs if o[1] == 0][:250]; random.shuffle(objs)
print("장애물 조각", len(objs), "| 클립", len(clips), flush=True)
out = W / ("pos" if mode == "train" else "pos_holdout"); (out / "images").mkdir(parents=True, exist_ok=True); (out / "labels").mkdir(exist_ok=True)
def ov(b, v): return max(0, min(b[2], v[2]) - max(b[0], v[0])) * max(0, min(b[3], v[3]) - max(b[1], v[1]))
oi = 0; n = 0; meta = []
for ci, d in enumerate(clips):
    fr = sorted(d.glob("*.jpg")); pick = [fr[int(i * (len(fr) - 1) / 4)] for i in range(5)] if len(fr) >= 5 else fr
    ims = [cv2.resize(cv2.imread(str(f)), (1280, 720), interpolation=cv2.INTER_AREA) for f in pick]
    vbs = []
    for im in ims:
        r = vm.predict(im, classes=[2, 3, 5, 7], conf=0.15, imgsz=1280, device="cpu", verbose=False)[0]
        vbs.append(r.boxes.xyxy.tolist() if r.boxes is not None else [])
    pts = [((v[0] + v[2]) / 2, v[3], v[2] - v[0]) for vb in vbs for v in vb if 20 <= v[2] - v[0] <= 160 and (v[3] - v[1]) < 1.6 * (v[2] - v[0])]
    if len(pts) < 2: continue
    for fi, (im, vb) in enumerate(zip(ims, vbs)):
        im = im.copy(); placed = []
        for _ in range(random.choice([1, 1, 2])):
            for _try in range(12):
                px, py, cw = random.choice(pts); px += random.uniform(-0.3, 0.3) * cw
                stem, c, x1, y1, w, h = objs[oi % len(objs)]
                H = float(np.clip(cw * random.uniform(0.3, 0.65), 9, 46)); s = H / h; Wd = max(4.0, w * s)
                box = [px - Wd / 2, py - H, px + Wd / 2, py]
                if box[0] < 4 or box[1] < 4 or box[2] > 1276 or box[3] > 716: continue
                if any(ov(box, [v[0] - 6, v[1] - 6, v[2] + 6, v[3] + 6]) > 0 for v in vb) or any(ov(box, [p[0] - 10, p[1] - 10, p[2] + 10, p[3] + 10]) > 0 for p in placed): continue
                oi += 1
                o = cv2.imread(str(W / f"yolo/images/{src}/{stem}.jpg")); m = 0.18
                cx1, cy1, cx2, cy2 = int(max(0, x1 - m * w)), int(max(0, y1 - m * h)), int(min(640, x1 + w + m * w)), int(min(360, y1 + h + m * h))
                crop = o[cy1:cy2, cx1:cx2]; tw, th = max(3, round((cx2 - cx1) * s)), max(3, round((cy2 - cy1) * s))
                crop = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
                dx, dy = round(box[0] - (x1 - cx1) * s), round(box[1] - (y1 - cy1) * s)
                if dx < 0 or dy < 0 or dx + tw > 1280 or dy + th > 720: continue
                dst = im[dy:dy + th, dx:dx + tw].astype(np.float32)
                a = np.zeros((th, tw), np.float32); ix1, iy1 = round((x1 - cx1) * s), round((y1 - cy1) * s)
                a[max(0, iy1):min(th, iy1 + round(H)), max(0, ix1):min(tw, ix1 + round(Wd))] = 1
                k = max(3, int(min(tw, th) * 0.25) | 1); a = cv2.GaussianBlur(a, (k, k), 0)
                ring = a < 0.5
                if ring.sum() > 4: crop += (dst[ring].mean(0) - crop[ring].mean(0)) * 0.8       # 둘레 밝기를 붙일 자리에 맞춤
                im[dy:dy + th, dx:dx + tw] = np.clip(crop * a[..., None] + dst * (1 - a[..., None]), 0, 255).astype(np.uint8)
                placed.append(box + [c]); break
        if not placed: continue
        im = cv2.GaussianBlur(im, (3, 3), 0) if random.random() < 0.3 else im
        for wsz in ((640, 360), (426, 240), (214, 120)):          # 원래 크기, 구역을 640·1280 으로 넣었을 때 크기
            p = random.choice(placed); cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
            x0 = int(np.clip(cx - wsz[0] * random.uniform(0.2, 0.8), 0, 1280 - wsz[0])); y0 = int(np.clip(cy - wsz[1] * random.uniform(0.2, 0.8), 0, 720 - wsz[1]))
            lab = []
            for q in placed:
                ix = ov(q[:4], [x0, y0, x0 + wsz[0], y0 + wsz[1]]) / max(1.0, (q[2] - q[0]) * (q[3] - q[1]))
                if ix < 0.7: continue
                bx1, by1, bx2, by2 = max(q[0], x0) - x0, max(q[1], y0) - y0, min(q[2], x0 + wsz[0]) - x0, min(q[3], y0 + wsz[1]) - y0
                lab.append(f"{q[4]} {(bx1 + bx2) / 2 / wsz[0]:.5f} {(by1 + by2) / 2 / wsz[1]:.5f} {(bx2 - bx1) / wsz[0]:.5f} {(by2 - by1) / wsz[1]:.5f}")
            if not lab: continue
            name = f"pos_{d.name}_{fi}_{wsz[0]}"
            cv2.imwrite(str(out / "images" / f"{name}.jpg"), cv2.resize(im[y0:y0 + wsz[1], x0:x0 + wsz[0]], (640, 360), interpolation=cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            open(out / "labels" / f"{name}.txt", "w").write("\n".join(lab) + "\n"); n += 1
            meta.append(dict(name=name, win=wsz[0], h=[round((q[3] - q[1]) * 640 / wsz[0], 1) for q in placed]))
    if ci % 20 == 0: print(ci, n, flush=True)
json.dump(meta, open(out / "meta.json", "w")); print("POS_DONE", n)
