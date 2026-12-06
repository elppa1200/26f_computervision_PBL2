"""p08 보류 클립(학습에 안 씀)에 검증용 장애물 조각을 붙인 402장: 정답 상자를 찾은 비율과 엉뚱한 상자 수 (conf 0.3, imgsz 640)."""
import sys
from pathlib import Path
from ultralytics import YOLO
W = Path(sys.argv[1]); fs = sorted((W / "pos_holdout/images").glob("*.jpg"))
for mp in sys.argv[2:]:
    m = YOLO(mp); tp = fn = extra = 0; small = [0, 0]
    for i in range(0, len(fs), 16):
        for f, r in zip(fs[i:i + 16], m.predict([str(x) for x in fs[i:i + 16]], conf=0.3, imgsz=640, classes=[0, 1], device="cpu", verbose=False)):
            gts = []
            for l in open(W / "pos_holdout/labels" / (f.stem + ".txt")).read().split("\n"):
                if l.strip():
                    _, cx, cy, w, h = map(float, l.split()); gts.append((cx * 640, cy * 360, w * 640, h * 360))
            det = r.boxes.xyxy.tolist() if r.boxes is not None else []; used = set()
            for cx, cy, w, h in gts:
                hit = next((j for j, d in enumerate(det) if j not in used and d[0] - 4 <= cx <= d[2] + 4 and d[1] - 4 <= cy <= d[3] + 4 and (d[2] - d[0]) < 3 * w + 12), None)
                if hit is None: fn += 1
                else: used.add(hit); tp += 1
                if h < 25: small[0] += hit is not None; small[1] += 1
            extra += len(det) - len(used)
    print(f"{Path(mp).stem}: 찾음 {tp}/{tp + fn} ({tp / (tp + fn):.0%}) | 25px 미만 {small[0]}/{small[1]} ({small[0] / max(1, small[1]):.0%}) | 엉뚱한 상자 {extra}")
