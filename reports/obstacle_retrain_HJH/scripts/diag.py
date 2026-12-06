"""관문2만 따로: A 영상은 라바콘 둘레 구역에서 라바콘 검출 신뢰도, B 영상은 화면 전체 구역에서 헛검출(차 위 제외).
시스템과 같게 구역(가로 1/3, 세로 1/2)을 640·1280 두 크기로 검사. conf 0.05 까지 모아 기준값별로 본다."""
import sys, json, glob
from pathlib import Path
import cv2
from ultralytics import YOLO
W = Path(sys.argv[1]); vm = YOLO(sys.argv[2]); models = {Path(p).stem: YOLO(p) for p in sys.argv[3:]}
out = []
def inter(b, v):
    return max(0, min(b[2], v[2]) - max(b[0], v[0])) * max(0, min(b[3], v[3]) - max(b[1], v[1]))
for jf in sorted(glob.glob(str(W / "dev/[AB]_*[0-9].json"))):
    meta = json.load(open(jf)); vid = meta["video_id"]; cap = cv2.VideoCapture(str(W / f"dev/{vid}.mp4")); fi = -1
    while True:
        ok, im = cap.read(); fi += 1
        if not ok: break
        if fi % 3: continue
        H, Wd = im.shape[:2]; ww, hh = Wd // 3, H // 2
        if meta["type"] == "A":
            x1, y1, x2, y2 = meta["obstacle"]["box"]; cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            wins = [(min(max(0, cx - ww // 2), Wd - ww), min(max(0, cy - hh // 2), H - hh))]
            g = [x1 - 6, y1 - 6, x2 + 6, y2 + 6]
        else:
            wins = [(x, y) for y in (0, H - hh) for x in (0, ww, Wd - ww)]; g = None
        vr = vm.predict(im, classes=[2, 3, 5, 7], conf=0.15, imgsz=1280, device="cpu", verbose=False)[0]
        vb = vr.boxes.xyxy.tolist() if vr.boxes is not None else []
        for name, m in models.items():
            for sz in (640, 1280):
                res = m.predict([im[y:y + hh, x:x + ww] for x, y in wins], conf=0.05, imgsz=sz, classes=[0, 1], device="cpu", verbose=False)
                for (x, y), r in zip(wins, res):
                    for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                        box = [b[0] + x, b[1] + y, b[2] + x, b[3] + y]; a = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
                        onv = max([inter(box, v) / a for v in vb] or [0])
                        hit = bool(g and inter(box, g) > 0)
                        out.append(dict(vid=vid, type=meta["type"], f=fi, model=name, sz=sz, conf=round(s, 3), hit=hit, onv=round(onv, 2), box=[round(v) for v in box]))
        out.append(dict(vid=vid, type=meta["type"], f=fi, model="_frame"))
    print("done", vid, flush=True)
json.dump(out, open(W / "diag.json", "w")); print("DIAG_DONE")
