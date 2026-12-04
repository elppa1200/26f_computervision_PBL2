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
"""

from __future__ import annotations


def _inside_ratio(b, v) -> float:
    """상자 b 넓이 중 상자 v 안에 든 비율."""
    ix = max(0.0, min(b[2], v[2]) - max(b[0], v[0]))
    iy = max(0.0, min(b[3], v[3]) - max(b[1], v[1]))
    area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area


def make_scan_roi(imgsz=None, vehicle_boxes=None, on_vehicle: float = 0.5):
    """main scan_roi(model, frame, rect, hazard_ids, conf, device) 와 같은 모양의 함수를 만든다.
    imgsz: None 이면 main 과 같은 입력 크기, 숫자 하나 또는 여러 개(목록·'640,1280')면 그 크기들로 모두 검사해서 합친다. vehicle_boxes: 지금 프레임의 차 상자 [(x1,y1,x2,y2), ...] 를 돌려주는 함수."""

    if isinstance(imgsz, str):
        imgsz = [int(v) for v in imgsz.split(",") if v.strip()]
    sizes = [None] if not imgsz else ([imgsz] if isinstance(imgsz, int) else list(imgsz))

    def scan_roi(model, frame, rect, hazard_ids, conf, device):
        x1, y1, x2, y2 = rect
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return []
        vb = list(vehicle_boxes()) if vehicle_boxes is not None else []
        out = []
        for sz in sizes:
            out += _detect(model, crop, x1, y1, hazard_ids, conf, device, sz, vb, on_vehicle)
        return out

    return scan_roi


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
