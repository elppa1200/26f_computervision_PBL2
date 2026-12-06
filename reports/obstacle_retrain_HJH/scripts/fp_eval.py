"""학습에 안 쓴 p08 보류 사진(장애물 없음)에서 헛검출 수, yolo_cctv 검증의 '멀리서 본' 사진은 코랩 표로 따로 봄."""
import sys, json
from pathlib import Path
from ultralytics import YOLO
W = Path(sys.argv[1]); m = YOLO(sys.argv[2])
ho = json.load(open(W / "neg/split.json"))["holdout"]
n = imgs = 0
for sz in (640, 1280):
    for i in range(0, len(ho), 16):
        for r in m.predict([str(W / "neg/img" / x) for x in ho[i:i + 16]], conf=0.3, imgsz=sz, classes=[0, 1], device="cpu", verbose=False):
            k = 0 if r.boxes is None else len(r.boxes); n += k; imgs += k > 0
print(f"{sys.argv[2].split('/')[-1]}: 보류 {len(ho)}장 x 2크기 | 헛검출 상자 {n} | 헛검출 있는 검사 {imgs}/{2 * len(ho)}")
