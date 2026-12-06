"""실제 CCTV 라바콘 확인(정답 라벨 없음, 참고용): p08 12/7 클립(도로 옆 실제 라바콘이 있는 날, 어떤 학습에도 안 씀)에서
주황색 세로 물체로 잡힌 검출 수를 모델끼리 비교. 화면을 9구역으로 잘라 640·1280 검사, conf 0.3."""
import sys
from pathlib import Path
import cv2
from ultralytics import YOLO
W = Path(sys.argv[1]); clips = sorted(d for d in (W / "cctv_z05").iterdir() if d.name.split("_")[1] == "20221207")[::2]
wins = [(x, y) for y in (0, 180, 360) for x in (0, 320, 640)]
def orange(im, b):
    p = im[max(0, int(b[1])):int(b[3]), max(0, int(b[0])):int(b[2])]
    if p.size == 0: return 0
    h = cv2.cvtColor(p, cv2.COLOR_BGR2HSV); return float((((h[..., 0] < 20) | (h[..., 0] > 168)) & (h[..., 1] > 70) & (h[..., 2] > 90)).mean())
frames = []
for d in clips:
    fr = sorted(d.glob("*.jpg"))
    if fr: frames.append(cv2.resize(cv2.imread(str(fr[len(fr) // 2])), (1280, 720), interpolation=cv2.INTER_AREA))
for mp in sys.argv[2:]:
    m = YOLO(mp); cone = other = 0
    for im in frames:
        seen = []
        for sz in (640, 1280):
            for (x, y), r in zip(wins, m.predict([im[y:y + 360, x:x + 640] for x, y in wins], conf=0.3, imgsz=sz, classes=[1], device="cpu", verbose=False)):
                for b in (r.boxes.xyxy.tolist() if r.boxes is not None else []):
                    B = [b[0] + x, b[1] + y, b[2] + x, b[3] + y]; c = ((B[0] + B[2]) / 2, (B[1] + B[3]) / 2)
                    if any(abs(c[0] - s[0]) < 12 and abs(c[1] - s[1]) < 12 for s in seen): continue
                    seen.append(c)
                    if orange(im, B) > 0.08 and (B[3] - B[1]) > 0.8 * (B[2] - B[0]): cone += 1
                    else: other += 1
    print(f"{Path(mp).stem}: 프레임 {len(frames)} | 주황색 세로 물체(라바콘 추정) {cone} | 그 밖의 검출 {other}")
