"""팀 시스템(main 의 detect_system.py)에 차선 기반 이상주행 판정을 끼워서 실행한다.

main 코드는 한 글자도 고치지 않는다. main 의 '모션 규칙'(MotionRuleDetector)은 그대로 돌리고,
anomaly.online.AnomalyDetector(차선 기준 차로변경·실선 침범·연속 차로변경 + 차로폭 기준 급회피·급감속·정지)를
같은 자리에 함께 돌려 둘 중 하나라도 잡으면 이상주행으로 보고한다.
나머지(차량 추적, 차로 위반 모델, 경보 구역, 장애물 검사, 저장)는 main 그대로 쓴다.

    python -m anomaly.system_lane --system SYSTEM_DIR --lanes 카메라차선.json  [detect_system.py 옵션들 ...]
    예) python -m anomaly.system_lane --system /content/system --lanes v/A_104_1280_00_lanes.json \
            --source v/A_104_1280_00.mp4 --out-dir runs/A_104_1280_00 --min-vehicles 2

왜 바꾸나 (시험 점수가 아니라 데이터 정의에서 나온 이유)
  AI Hub 국도 CCTV 이상주행은 '차선을 기준으로' 정의된 행동(차로변경 방식·실선 침범 등)이고,
  실제 추적으로 재 보면 옆으로 움직이는 속도는 정상 차로변경과 비슷하다(0.1~0.4 차로폭/초).
  그래서 차선 정보 없이 속도만 보는 main 규칙(급회피 0.6 이상)으로는 원리상 잡을 수 없다.

주의 (발표 때 밝힐 것)
  - 판정 기준값은 예전에 AI Hub 검증용(VL) 라벨로 정한 그대로다 (이번 시험을 보고 바꾸지 않음).
    시험 영상도 검증용 데이터라 점수가 조금 높게 나올 수 있다. 나중에 학습용 라벨로 다시 정할 예정.
  - 차선 위치는 카메라 설치 때 한 번 그리는 설정값이다 (anomaly.lane_tool). 시험에서는 AI Hub 차선 라벨에서 가져온다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .obstacle_zoom import make_scan_roi
from .online import DEFAULT_REPORT, AnomalyDetector, lanes_from_config


def _mask_fn(path, now_frame):
    """가림 영역 JSON → 지금 프레임의 가림 상자를 돌려주는 함수 (없으면 None)."""
    if not path:
        return None
    from .static_mask import boxes_at, load
    segs = load(path)
    return lambda: boxes_at(segs, now_frame[0])


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--system", required=True, help="main 을 받은 폴더 (detect_system.py 가 있는 곳)")
    ap.add_argument("--lanes", required=True, help="카메라 차선 설정 JSON (lane_tool 형식, 또는 구간별 {\"segments\": [{\"start\": 프레임, ...}]})")
    ap.add_argument("--obstacle-imgsz", default=None,
                    help="경보 구역을 장애물 모델에 넣는 입력 크기 (기본: main 과 같음). 640,1280 = 원래 크기와 확대 둘 다 검사해서 작은 물체도 찾기 (anomaly/obstacle_zoom.py)")
    ap.add_argument("--drop-on-vehicles", action="store_true", help="추적 중인 차 위에 나온 장애물은 버림 (anomaly/obstacle_zoom.py)")
    ap.add_argument("--obstacle-persist", type=int, default=1,
                    help="같은 자리에서 몇 번 잡혀야 장애물로 인정할지 (기본 1 = main 과 같음, anomaly/obstacle_zoom.py 3번 설명)")
    ap.add_argument("--recheck-vehicles", action="store_true",
                    help="장애물 후보 둘레를 확대해 차가 있으면 버림 (멀리 있는 작은 차, anomaly/obstacle_zoom.py 4번 설명)")
    ap.add_argument("--static-mask", default=None,
                    help="바닥 표시 가림 영역 JSON (anomaly/static_mask.py 로 평소 화면에서 만든 것)")
    ap.add_argument("--obstacle-persist-sec", type=float, default=1.5, help="위 횟수를 세는 최근 시간(초)")
    ap.add_argument("--tracker", default=None,
                    help="차 따라가기(ByteTrack) 설정 파일. 예: anomaly/bytetrack_cctv.yaml (국도 CCTV 10fps·작은 차용, 파일 안 설명 참고)")
    a, rest = ap.parse_known_args()

    sys.path.insert(0, str(Path(a.system).resolve()))
    import detect_system as ds                                  # main 코드 그대로

    cfg = json.loads(Path(a.lanes).read_text(encoding="utf-8"))
    # 카메라 방향이 바뀌는 영상(시험 영상처럼 클립을 이어 붙인 것)은 구간마다 차선 설정이 있다
    segments = cfg["segments"] if "segments" in cfg else [dict(cfg, start=0)]
    segments = sorted(segments, key=lambda s: s["start"])

    MainMotion = ds.MotionRuleDetector                          # main 원래 속도 규칙 (그대로 함께 돌림)
    now_boxes: list = []                                        # 지금 프레임의 차 상자
    now_frame = [0, 30.0]                                       # 지금 프레임 번호, fps (장애물 반복 확인용)

    class LanePlusMotion:
        """main 의 MotionRuleDetector 와 같은 모양: (fps, (w, h)) 로 만들고 update(frame, boxes) → 이벤트 목록.
        main 원래 속도 규칙 + 차선 기반 판정을 함께 돌려 둘 중 하나라도 잡으면 보고한다.
        (차선 설정이 없거나 틀린 다른 CCTV 에서도 main 규칙이 기본으로 동작하게)
        차선 판정의 급회피·급감속·정지는 main 규칙과 이름이 같아 헷갈리지 않게 'lane_' 을 붙인다."""

        def __init__(self, fps: float, frame_wh: tuple[int, int]):
            self.fps, self.wh, self.k = fps, frame_wh, -1
            self.main = MainMotion(fps, frame_wh)
            self.det = None

        def update(self, frame_idx: int, boxes) -> list[dict]:
            boxes = list(boxes)
            now_boxes[:] = [b[1:] for b in boxes]               # 장애물 검사에서 '차 위 장애물' 거를 때 씀
            now_frame[:] = [frame_idx, self.fps]
            events = self.main.update(frame_idx, boxes)
            k = max(i for i, s in enumerate(segments) if s["start"] <= frame_idx) if frame_idx >= segments[0]["start"] else 0
            pending = []
            if k != self.k:                                     # 카메라 방향이 바뀌면 그 구간 차선으로 새로 시작
                if self.det is not None:                        # 확인 대기 중이던 차선 넘음은 버리지 않고 확정 (예전엔 버려졌음)
                    pending = self.det.finish(frame_idx)
                self.k = k
                self.det = AnomalyDetector(lanes_from_config(segments[k], *self.wh), self.fps, frame_wh=self.wh)
            for e in pending + self.det.update(frame_idx, [(int(t), x1, y1, x2, y2) for t, x1, y1, x2, y2 in boxes]):
                if e["type"] in ds.MOTION_TYPES:
                    e = dict(e, type=f"lane_{e['type']}")
                events.append(e)
            return events

    ds.MotionRuleDetector = LanePlusMotion
    if a.tracker:                                               # main 은 tracker="bytetrack.yaml" 로 고정이라 호출할 때 바꿔 끼움
        from ultralytics.engine.model import Model
        tracker = str(Path(a.tracker).resolve())
        _track = Model.track

        def track(self, *args, **kw):
            if kw.get("tracker") in (None, "bytetrack.yaml"):
                kw["tracker"] = tracker
            return _track(self, *args, **kw)
        Model.track = track
    if a.obstacle_imgsz or a.drop_on_vehicles or a.obstacle_persist > 1 or a.recheck_vehicles or a.static_mask:   # 장애물 검사도 CCTV 에 맞게 (obstacle_zoom.py 설명 참고)
        vmodel = None
        if a.recheck_vehicles:
            from ultralytics import YOLO
            vmodel = YOLO(str(Path(a.system) / "yolov8m.pt"))
        ds.scan_roi = make_scan_roi(a.obstacle_imgsz, (lambda: now_boxes) if a.drop_on_vehicles else None,
                                    persist=a.obstacle_persist, now=lambda: tuple(now_frame), persist_sec=a.obstacle_persist_sec,
                                    vehicle_model=vmodel, static_mask=_mask_fn(a.static_mask, now_frame))
    ds.EVENT_LABEL.update({"lane_change": "LANE", "solid_cross": "SOLID", "multi_lane_change": "MULTI",
                           "lane_swerve": "L-SWERVE", "lane_hard_brake": "L-BRAKE", "lane_stop": "L-STOP"})
    if "--anomaly-types" not in rest:                           # main 기본 종류 + 내 판정기의 기본 보고 종류 (예전에 정한 그대로)
        mine = [f"lane_{t}" if t in ds.MOTION_TYPES else t for t in DEFAULT_REPORT]
        rest += ["--anomaly-types", ",".join(list(ds.MOTION_TYPES) + mine)]
    sys.argv = ["detect_system.py"] + rest
    ds.main()


if __name__ == "__main__":
    main()
