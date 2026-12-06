"""경보 구역 장애물 검사를 CCTV 에 맞게 고친 것 (main 의 scan_roi 와 같은 모양으로 바꿔 끼운다).

main 의 scan_roi 는 경보 구역을 잘라 장애물 모델에 기본 입력 크기(640)로 넣는다.
고친 점 두 가지 (시험 점수가 아니라 모델 학습 조건과 정의에서 나온 이유)

1) 확대해서도 넣기 (--obstacle-imgsz 640,1280 = 원래 크기와 확대 크기 둘 다 검사)
   장애물 모델은 차 앞 카메라 사진(640 입력)으로 배웠고, 학습 사진 속 라바콘은 입력에서 대략 30~70px 이다
   (배한원 val_batch 사진에서 잼). 국도 CCTV 는 멀리 위에서 보므로 실제 크기 라바콘(약 70cm)이 화면에서 약 15px,
   경보 구역(약 430px 폭)을 640 으로 넣으면 약 22px 이라 배운 크기보다 작다.
   1280 으로 넣으면 약 45px 로 배운 크기 범위 안에 들어온다.
   다만 원래 큰 물체는 확대하면 오히려 배운 크기를 넘으므로, 원래 크기(640)와 확대(1280) 둘 다 검사해서 합친다.
   (B 영상에 라바콘을 붙여 확인: 15px 라바콘 찾은 비율 640 0% → 1280 39%, 30px 는 640 93% / 1280 76%)

2) 지금 추적 중인 차 위에 나온 장애물은 버리기 (--drop-on-vehicles)
   경보 구역에는 차가 많은데 장애물 모델이 차 일부를 장애물로 잘못 잡는 경우가 있다.
   차량 추적기가 차라고 한 자리는 '도로 위 장애물'이 아니므로 뺀다.
   (장애물 상자 넓이의 절반 이상이 어떤 차 상자 안에 있으면 버림)

3) 같은 자리에서 여러 번 잡혀야 장애물로 인정 (--obstacle-persist K)
   도로 위 장애물은 움직이지 않으므로 같은 자리에서 계속 보여야 한다. 원래는 한 번(한 프레임)만 잡혀도 경보.
   개발용 영상(학습용 Training 클립, 시험 영상과 다름)에서 라바콘 둘레를 매 프레임 검사해 보니
   진짜 라바콘은 같은 자리에서 대부분 프레임에 잡히고(카메라 009 40~60%, 109 97%),
   헛검출은 대부분 1~2 프레임만 나왔다 사라졌다.
   그래서 최근 --obstacle-persist-sec 초(기본 1.5초 = main 경보 구역 검사 시간) 안의 서로 다른 검사 프레임 중
   K 번 이상 같은 자리(상자 크기 또는 10px 안)에 잡힌 것만 장애물로 본다. K=1 이면 원래와 같다.

4) 장애물 후보 둘레를 확대해서 차가 있는지 다시 보기 (--recheck-vehicles)
   2) 는 차 추적기가 찾은 차만 알아서, 멀리 있는 작은 차(추적기가 놓친 차)는 장애물로 남았다.
   후보가 나왔을 때만 그 둘레(후보 크기 4배, 최소 64px)를 잘라 차 검출 모델(main 의 yolov8m, 같은 차 종류·신뢰도 0.15)에
   확대해 넣고, 후보 넓이의 절반 이상이 차 상자 안이면 버린다. 2) 를 작은 차까지 넓힌 것.
   (개발용 B_109 헛경보의 먼 차는 걸러지고, 개발용 A 영상 진짜 라바콘 54 프레임은 하나도 안 버려짐을 확인)

5) 바닥 표시 가리기 (--static-mask, anomaly/static_mask.py)
   도로에 칠한 글자·차선은 움직이지 않아서 3) 을 통과한다. 평소 화면에서 늘 잡히는 자리를 미리 가림 영역으로 만들어 두고,
   장애물 후보 가운데가 그 안이면 버린다.
"""

from __future__ import annotations


def _inside_ratio(b, v) -> float:
    """상자 b 넓이 중 상자 v 안에 든 비율."""
    ix = max(0.0, min(b[2], v[2]) - max(b[0], v[0]))
    iy = max(0.0, min(b[3], v[3]) - max(b[1], v[1]))
    area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area


def make_scan_roi(imgsz=None, vehicle_boxes=None, on_vehicle: float = 0.5,
                  persist: int = 1, now=None, persist_sec: float = 1.5, vehicle_model=None, vehicle_conf: float = 0.15,
                  static_mask=None):
    """main scan_roi(model, frame, rect, hazard_ids, conf, device) 와 같은 모양의 함수를 만든다.
    imgsz: None 이면 main 과 같은 입력 크기, 숫자 하나 또는 여러 개(목록·'640,1280')면 그 크기들로 모두 검사해서 합친다. vehicle_boxes: 지금 프레임의 차 상자 [(x1,y1,x2,y2), ...] 를 돌려주는 함수.
    persist: 같은 자리에서 몇 번(서로 다른 검사 프레임) 잡혀야 인정할지. now: (지금 프레임 번호, fps) 를 돌려주는 함수 (persist>1 일 때 필요).
    vehicle_model: 주면 후보 둘레를 확대해 차가 있으면 버림 (4번 설명).
    static_mask: 지금 프레임의 가림 상자 목록을 돌려주는 함수 (5번 설명)."""

    if isinstance(imgsz, str):
        imgsz = [int(v) for v in imgsz.split(",") if v.strip()]
    sizes = [None] if not imgsz else ([imgsz] if isinstance(imgsz, int) else list(imgsz))

    history: list[tuple[int, float, float]] = []                # (검사 프레임, 중심 x, 중심 y)

    def scan_roi(model, frame, rect, hazard_ids, conf, device):
        x1, y1, x2, y2 = rect
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return []
        vb = list(vehicle_boxes()) if vehicle_boxes is not None else []
        out = []
        for sz in sizes:
            out += _detect(model, crop, x1, y1, hazard_ids, conf, device, sz, vb, on_vehicle)
        if static_mask is not None and out:
            from .static_mask import masked
            mb = static_mask()
            out = [o for o in out if not masked(o["box"], mb)]
        if vehicle_model is not None and out:
            out = [o for o in out if not _car_around(vehicle_model, frame, o["box"], vehicle_conf, device, on_vehicle)]
        if persist <= 1:
            return out
        f, fps = now()
        if history and history[-1][0] > f:                     # 새 영상 시작 (프레임 번호가 줄어듦)
            history.clear()
        history[:] = [h for h in history if f - h[0] <= persist_sec * fps]
        kept = []
        for o in out:
            bx1, by1, bx2, by2 = o["box"]
            cx, cy, rad = (bx1 + bx2) / 2, (by1 + by2) / 2, max(10, bx2 - bx1, by2 - by1)
            seen = {h[0] for h in history if h[0] != f and abs(h[1] - cx) <= rad and abs(h[2] - cy) <= rad}
            if len(seen) + 1 >= persist:
                kept.append(o)
        history.extend((f, (o["box"][0] + o["box"][2]) / 2, (o["box"][1] + o["box"][3]) / 2) for o in out)
        return kept

    return scan_roi


VEHICLE_CLASSES = [2, 3, 5, 7]    # COCO: car, motorcycle, bus, truck (main 과 같음)


def _car_around(vmodel, frame, box, conf, device, on_vehicle) -> bool:
    """후보 상자 둘레를 잘라 확대해서 차 검출 → 후보 넓이의 on_vehicle 이상이 어떤 차 상자 안이면 True."""
    H, W = frame.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(64, 4 * max(box[2] - box[0], box[3] - box[1]))
    x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x2, y2 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    res = vmodel.predict(frame[y1:y2, x1:x2], classes=VEHICLE_CLASSES, conf=conf, imgsz=320, device=device,
                         half=device != "cpu", verbose=False)[0]
    if res.boxes is None:
        return False
    return any(_inside_ratio(box, (a + x1, b + y1, c + x1, d + y1)) >= on_vehicle for a, b, c, d in res.boxes.xyxy.tolist())


def _detect(model, crop, x1, y1, hazard_ids, conf, device, sz, vb, on_vehicle) -> list[dict]:
    kw = {} if sz is None else {"imgsz": sz}
    res = model.predict(crop, conf=conf, device=device, half=device != "cpu", verbose=False, **kw)[0]
    if res.boxes is None:
        return []
    out = []
    for (bx1, by1, bx2, by2), c, s in zip(res.boxes.xyxy.cpu().numpy().astype(int),
                                          res.boxes.cls.cpu().numpy().astype(int),
                                          res.boxes.conf.cpu().numpy()):
        if int(c) not in hazard_ids:
            continue
        box = (int(bx1 + x1), int(by1 + y1), int(bx2 + x1), int(by2 + y1))
        if any(_inside_ratio(box, v) >= on_vehicle for v in vb):
            continue
        out.append({"name": res.names[int(c)], "conf": float(s), "box": box})
    return out
