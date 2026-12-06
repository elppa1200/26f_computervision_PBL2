"""헛검출 자리 둘레를 잘라 '장애물 아님'(빈 라벨) 학습 사진 만들기.
주의: 이 카메라(p08)에는 도로 위 진짜 라바콘이 있어서, 주황색 라바콘처럼 보이는 검출이 든 조각은 전부 버린다."""
import sys, json, collections
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO
W = Path(sys.argv[1]); rows = json.load(open(W / "mined/fp.json"))
m = YOLO(str(W / "dl/obstacle_cctv.pt"))
out = W / "neg"; (out / "img").mkdir(parents=True, exist_ok=True)

def orange(im, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    p = im[max(0, y1):y2, max(0, x1):x2]
    if p.size == 0: return 0.0
    h = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    mask = ((h[..., 0] < 20) | (h[..., 0] > 168)) & (h[..., 1] > 70) & (h[..., 2] > 90)
    return float(mask.mean())

by = collections.defaultdict(list)
for r in rows: by[(r["clip"], r["frame"])].append(r)
meta, n = [], 0
for (clip, frame), rs in sorted(by.items()):
    day = clip.split("_")[1]
    im = cv2.resize(cv2.imread(str(W / "cctv_z05" / clip / frame)), (1280, 720), interpolation=cv2.INTER_AREA)
    for r in rs: r["orange"] = orange(im, r["box"])
    cone_like = [r for r in rs if r["on_vehicle"] < 0.5 and r["orange"] > 0.08]
    used = []
    for r in sorted(rs, key=lambda r: -r["conf"]):
        if r in cone_like: continue
        cx, cy = (r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2
        w, h = (640, 360) if r["sz"] == 640 else (320, 180)
        if any(abs(cx - u[0]) < w / 4 and abs(cy - u[1]) < h / 4 and u[2] == w for u in used): continue
        x1 = int(min(max(0, cx - w / 2), 1280 - w)); y1 = int(min(max(0, cy - h / 2), 720 - h))
        # 조각 안에 라바콘 같은 검출이 하나라도 있으면 버림
        if any(c["box"][2] > x1 and c["box"][0] < x1 + w and c["box"][3] > y1 and c["box"][1] < y1 + h for c in cone_like): continue
        crop = cv2.resize(im[y1:y1 + h, x1:x1 + w], (640, 360), interpolation=cv2.INTER_LINEAR)
        # 낮은 신뢰도로 다시 검사: 주황색 물체가 잡히면 버림 (놓친 라바콘 대비)
        res = m.predict(crop, conf=0.08, imgsz=640, classes=[0, 1], device="cpu", verbose=False)[0]
        if any(orange(crop, b) > 0.08 and (b[3] - b[1]) > (b[2] - b[0]) * 0.8 for b in (res.boxes.xyxy.tolist() if res.boxes is not None else [])): continue
        used.append((cx, cy, w))
        name = f"neg_{clip}_{frame[-8:-4]}_{r['sz']}_{len(used)}.jpg"
        cv2.imwrite(str(out / "img" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        meta.append(dict(name=name, day=day, clip=clip, on_vehicle=r["on_vehicle"], conf=r["conf"], cls=r["cls"], sz=r["sz"]))
        n += 1
json.dump(meta, open(out / "meta.json", "w"))
print("조각", n, "| 날짜별", collections.Counter(x["day"] for x in meta), "| 차 위", sum(x["on_vehicle"] >= 0.5 for x in meta))
per = 96
for i in range(0, len(meta), per):
    t = [cv2.resize(cv2.imread(str(out / "img" / x["name"])), (200, 112)) for x in meta[i:i + per]]
    for k, c in enumerate(t): cv2.putText(c, str(i + k), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    t += [np.zeros((112, 200, 3), np.uint8)] * (-len(t) % 8)
    cv2.imwrite(str(out / f"sheet_{i // per}.jpg"), np.vstack([np.hstack(t[j:j + 8]) for j in range(0, len(t), 8)]), [cv2.IMWRITE_JPEG_QUALITY, 82])
print("sheets", (len(meta) + per - 1) // per)
