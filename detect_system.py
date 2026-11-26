"""도로 위 위험 지점 식별 시스템.

흐름:
    비정상주행 차량 검출·추적 -> 격자 셀별 누적
    -> 셀 위험 조건 충족 시 해당 셀만 장애물/표면 모델 스캔
    -> 장애물 확인 시 빨간 BBox 표시·로그 기록, 미확인 시 패스

비정상주행 판정 방식 2가지:
    1) 궤적 방식 (--lanes 지정, 권장): COCO 차량 검출 + ByteTrack 궤적을 카메라별 차선과 비교해
       차로변경·실선 넘음·연속 차로변경을 판정 (anomaly/online.py). 이벤트가 생긴 '위치'를 격자에 누적.
    2) 모델 방식 (--abnormal-model 지정): 비정상주행 클래스를 직접 검출하는 YOLO 모델 사용.

사용법:
    # 궤적 방식: 차선 설정 파일은 python -m anomaly.lane_tool draw 영상.mp4 cams/cam01.json 으로 만든다
    python detect_system.py --source video.mp4 \\
        --lanes cams/cam01.json --obstacle-model obstacle_best.pt
    # 모델 방식
    python detect_system.py --source video.mp4 \\
        --abnormal-model abnormal_best.pt --obstacle-model obstacle_best.pt \\
        --lane-model lane_best.pt --show
"""
import argparse
import csv
import os
from collections import defaultdict, deque

import cv2
import torch
from ultralytics import YOLO

from anomaly.online import DEFAULT_REPORT, EVENT_TYPES, AnomalyDetector, load_lane_config

# ---------------- 설정값 (실행 환경에 맞게 수정) ----------------

# 비정상주행 클래스 판별 키워드 (AI Hub an1~an7 기준)
ABNORMAL_PREFIX = ("an",)
ABNORMAL_KEYWORDS = ("abnormal", "비정상")

# 위험 아님으로 처리할 장애물 클래스 키워드 (크랙·맨홀·보수완료 포트홀 제외)
IGNORE_OBSTACLE_KEYWORDS = ("crack", "크랙", "manhole", "맨홀", "filled", "보수")

# 표시 색상 (BGR)
COLOR_ABNORMAL = (0, 165, 255)   # 비정상주행 차량 - 주황
COLOR_LANE = (255, 0, 255)       # 차로 위반 - 보라
COLOR_HAZARD = (0, 0, 255)       # 위험 지점 - 빨강
COLOR_GRID = (200, 200, 200)     # 격자 - 회색
COLOR_SUSPECT = (0, 255, 255)    # 스캔 대기 셀 - 노랑
COLOR_VEHICLE = (160, 160, 160)  # 궤적 방식: 정상 차량 - 회색
COLOR_LANE_LINE = (255, 200, 0)  # 궤적 방식: 차선 - 하늘색

# 궤적 방식에서 추적할 COCO 클래스 (car, motorcycle, bus, truck)
VEHICLE_CLASSES = [2, 3, 5, 7]
# 궤적 방식 이벤트 표시 이름 (cv2 글꼴은 한글 불가)
EVENT_LABEL = {"lane_change": "LANE", "solid_cross": "SOLID", "multi_lane_change": "MULTI",
               "straddle": "STRADDLE", "swerve": "SWERVE", "hard_brake": "BRAKE", "stop": "STOP"}


def parse_args():
    """실행 인자 정의."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="영상 파일 경로 또는 웹캠 번호")
    ap.add_argument("--abnormal-model", default=None, help="비정상주행 모델(.pt), 모델 방식일 때")
    ap.add_argument("--lanes", default=None, help="카메라 차선 설정 JSON, 궤적 방식일 때")
    ap.add_argument("--vehicle-model", default="yolov8m.pt", help="궤적 방식 차량 검출 모델 (COCO)")
    ap.add_argument("--vehicle-conf", type=float, default=0.1,
                    help="궤적 방식 검출 신뢰도 (ByteTrack이 낮은 점수 박스도 쓰므로 낮게)")
    ap.add_argument("--anomaly-types", default=",".join(DEFAULT_REPORT),
                    help=f"격자에 누적할 이벤트 (쉼표 구분, 선택: {','.join(EVENT_TYPES)})")
    ap.add_argument("--flag-hold", type=float, default=2.0, help="궤적 방식: 이상 차량 표시 유지(초)")
    ap.add_argument("--obstacle-model", required=True, help="도로장애물/표면 모델(.pt)")
    ap.add_argument("--lane-model", default=None, help="차로 위반 모델(.pt), 선택")
    ap.add_argument("--out-dir", default="runs/detect_system", help="결과 저장 폴더")
    ap.add_argument("--grid", default="4x6", help="격자 크기 (행x열)")
    ap.add_argument("--window", type=float, default=5.0, help="누적 시간 창(초)")
    ap.add_argument("--min-vehicles", type=int, default=3, help="위험 판정 최소 차량 수")
    ap.add_argument("--cooldown", type=float, default=3.0, help="셀 재스캔 대기(초)")
    ap.add_argument("--hold", type=float, default=3.0, help="위험 표시 유지(초)")
    ap.add_argument("--pad", type=float, default=0.5, help="스캔 영역 셀 확장 비율")
    ap.add_argument("--conf", type=float, default=0.3, help="비정상주행 검출 신뢰도")
    ap.add_argument("--obstacle-conf", type=float, default=0.3, help="장애물 검출 신뢰도")
    ap.add_argument("--abnormal-classes", default=None,
                    help="비정상 클래스 직접 지정 (쉼표 구분, 미지정 시 키워드 판별)")
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu",
                    help="기본: CUDA 가능 시 0(GPU), 불가 시 cpu")
    ap.add_argument("--show", action="store_true", help="실시간 창 표시 (q로 종료)")
    args = ap.parse_args()
    if not args.lanes and not args.abnormal_model:
        ap.error("--lanes(궤적 방식) 또는 --abnormal-model(모델 방식) 중 하나는 지정해야 함")
    return args


def pick_abnormal_ids(names, manual):
    """비정상주행 클래스 id 선별."""
    # 직접 지정 우선 적용
    if manual:
        wanted = {s.strip() for s in manual.split(",") if s.strip()}
        return {i for i, n in names.items() if n in wanted}
    # 키워드 기준 자동 판별
    ids = set()
    for i, n in names.items():
        low = n.lower()
        if low.startswith(ABNORMAL_PREFIX) or any(k in low for k in ABNORMAL_KEYWORDS):
            ids.add(i)
    return ids


def pick_hazard_ids(names):
    """위험 장애물 클래스 id 선별 (제외 키워드 적용)."""
    return {i for i, n in names.items()
            if not any(k in n.lower() for k in IGNORE_OBSTACLE_KEYWORDS)}


def get_fps(source):
    """영상 fps 조회, 실패 시 30 적용."""
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    cap.release()
    return fps if fps and fps > 1 else 30.0


class HazardGrid:
    """격자 셀별 비정상주행 누적 및 위험 판정."""

    def __init__(self, rows, cols, window_f, min_vehicles, cooldown_f, hold_f):
        self.rows, self.cols = rows, cols
        self.window_f = window_f          # 누적 시간 창 (프레임 단위)
        self.min_vehicles = min_vehicles
        self.cooldown_f = cooldown_f
        self.hold_f = hold_f
        self.events = defaultdict(deque)  # 셀 -> (프레임, 차량 id) 기록
        self.last_scan = {}               # 셀 -> 마지막 스캔 프레임
        self.hazards = {}                 # 셀 -> (만료 프레임, 장애물 목록)

    def cell_of(self, x, y, w, h):
        """좌표 -> 셀 (행, 열) 변환."""
        r = min(int(y * self.rows / h), self.rows - 1)
        c = min(int(x * self.cols / w), self.cols - 1)
        return r, c

    def cell_rect(self, cell, w, h, pad=0.0):
        """셀 -> 픽셀 영역 변환 (pad 비율만큼 확장)."""
        r, c = cell
        cw, ch = w / self.cols, h / self.rows
        x1, y1 = c * cw - cw * pad, r * ch - ch * pad
        x2, y2 = (c + 1) * cw + cw * pad, (r + 1) * ch + ch * pad
        return (max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2)))

    def add(self, cell, frame_idx, vid):
        """비정상주행 이벤트 추가."""
        self.events[cell].append((frame_idx, vid))

    def vehicles(self, cell, frame_idx):
        """시간 창 내 고유 차량 id 집합 반환 (만료 기록 제거)."""
        q = self.events[cell]
        while q and frame_idx - q[0][0] > self.window_f:
            q.popleft()
        return {v for _, v in q}

    def due_cells(self, frame_idx):
        """스캔 대상 셀 목록 반환 (조건 충족 + 쿨다운 경과)."""
        due = []
        for cell in list(self.events):
            ids = self.vehicles(cell, frame_idx)
            if len(ids) < self.min_vehicles:
                continue
            if frame_idx - self.last_scan.get(cell, -10**9) < self.cooldown_f:
                continue
            due.append((cell, ids))
        return due

    def mark_scanned(self, cell, frame_idx):
        """스캔 시점 기록."""
        self.last_scan[cell] = frame_idx

    def set_hazard(self, cell, frame_idx, obstacles):
        """위험 셀 등록."""
        self.hazards[cell] = (frame_idx + self.hold_f, obstacles)

    def active_hazards(self, frame_idx):
        """표시 유지 중인 위험 셀 반환 (만료 제거)."""
        for cell in [c for c, (exp, _) in self.hazards.items() if exp < frame_idx]:
            del self.hazards[cell]
        return self.hazards


def scan_cell(model, frame, rect, hazard_ids, conf, device):
    """셀 영역 장애물 스캔, 위험 장애물 목록 반환 (원본 좌표 기준)."""
    x1, y1, x2, y2 = rect
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return []
    res = model.predict(crop, conf=conf, device=device, verbose=False)[0]
    found = []
    if res.boxes is None:
        return found
    for (bx1, by1, bx2, by2), c, s in zip(res.boxes.xyxy.cpu().numpy().astype(int),
                                          res.boxes.cls.cpu().numpy().astype(int),
                                          res.boxes.conf.cpu().numpy()):
        if c not in hazard_ids:
            continue
        # crop 좌표 -> 원본 좌표 변환
        found.append({"name": res.names[c], "conf": float(s),
                      "box": (bx1 + x1, by1 + y1, bx2 + x1, by2 + y1)})
    return found


def draw_label(frame, text, x, y, color):
    """라벨 박스 표시."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 4, y), color, -1)
    cv2.putText(frame, text, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)


def draw_grid(frame, rows, cols):
    """격자 표시."""
    h, w = frame.shape[:2]
    for r in range(1, rows):
        cv2.line(frame, (0, h * r // rows), (w, h * r // rows), COLOR_GRID, 1)
    for c in range(1, cols):
        cv2.line(frame, (w * c // cols, 0), (w * c // cols, h), COLOR_GRID, 1)


def track_boxes(result):
    """추적 결과 -> (box, id, 클래스) 목록 변환."""
    b = result.boxes
    if b is None or b.id is None:
        return []
    return list(zip(b.xyxy.cpu().numpy().astype(int),
                    b.id.cpu().numpy().astype(int),
                    b.cls.cpu().numpy().astype(int)))


def main():
    args = parse_args()
    rows, cols = (int(v) for v in args.grid.lower().split("x"))
    source = int(args.source) if args.source.isdigit() else args.source
    os.makedirs(os.path.join(args.out_dir, "snapshots"), exist_ok=True)

    # 모델 로드
    trajectory_mode = args.lanes is not None
    abnormal_model = None if trajectory_mode else YOLO(args.abnormal_model)
    vehicle_model = YOLO(args.vehicle_model) if trajectory_mode else None
    obstacle_model = YOLO(args.obstacle_model)
    lane_model = YOLO(args.lane_model) if args.lane_model else None

    # 클래스 매핑 확인
    hazard_ids = pick_hazard_ids(obstacle_model.names)
    if trajectory_mode:
        report_types = {s.strip() for s in args.anomaly_types.split(",") if s.strip()}
        print("비정상주행 판정: 궤적 방식, 누적 이벤트:", sorted(report_types))
    else:
        abnormal_ids = pick_abnormal_ids(abnormal_model.names, args.abnormal_classes)
        print("비정상주행 클래스:", [abnormal_model.names[i] for i in sorted(abnormal_ids)])
        if not abnormal_ids:
            print("경고: 비정상주행 클래스 미검출, --abnormal-classes 지정 필요")
    print("위험 장애물 클래스:", [obstacle_model.names[i] for i in sorted(hazard_ids)])

    # 시간 단위 -> 프레임 단위 변환
    fps = get_fps(source)
    grid = HazardGrid(rows, cols, args.window * fps, args.min_vehicles,
                      args.cooldown * fps, args.hold * fps)

    # 로그 파일 준비
    log_path = os.path.join(args.out_dir, "events.csv")
    log_f = open(log_path, "w", newline="", encoding="utf-8-sig")
    log = csv.writer(log_f)
    log.writerow(["frame", "time_sec", "event", "cell", "vehicle_ids",
                  "obstacle", "conf", "box", "snapshot"])

    # 궤적 방식: 이상주행 이벤트 로그 (시간, 차량, 종류, 위치)
    anomaly_log = None
    if trajectory_mode:
        anomaly_f = open(os.path.join(args.out_dir, "anomaly_events.csv"), "w",
                         newline="", encoding="utf-8-sig")
        anomaly_log = csv.DictWriter(anomaly_f, extrasaction="ignore", fieldnames=[
            "frame", "time_sec", "track_id", "type", "x", "y", "line_id", "direction", "solid", "yellow",
            "v_lat", "speed_before", "speed_now", "stopped_s"])
        anomaly_log.writeheader()

    # 차량 검출·추적 (ByteTrack, ID 유지)
    if trajectory_mode:
        stream = vehicle_model.track(
            source=source, stream=True, persist=True, tracker="bytetrack.yaml",
            classes=VEHICLE_CLASSES, conf=args.vehicle_conf, device=args.device,
            half=args.device != "cpu", verbose=False,
        )
    else:
        stream = abnormal_model.track(
            source=source, stream=True, persist=True, tracker="bytetrack.yaml",
            conf=args.conf, device=args.device, half=args.device != "cpu", verbose=False,
        )

    writer = None
    detector = None
    lanes = None
    flagged = {}                     # 궤적 방식: 차량 id -> (표시 만료 프레임, 이벤트 종류)
    flag_hold_f = args.flag_hold * fps
    frame_idx = -1
    for result in stream:
        frame_idx += 1
        frame = result.orig_img.copy()
        h, w = frame.shape[:2]
        t = frame_idx / fps

        if trajectory_mode:
            # 첫 프레임에서 영상 해상도에 맞춰 차선 설정을 불러온다
            if detector is None:
                lanes = load_lane_config(args.lanes, w, h)
                detector = AnomalyDetector(lanes, fps, frame_wh=(w, h))
            for ln in lanes.lines:
                pts = ln["pts"].astype(int).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], False, COLOR_LANE_LINE, 1, cv2.LINE_AA)
            # 차량 궤적 -> 이상주행 판정 -> 이벤트 '발생 위치'를 셀에 누적
            boxes = track_boxes(result)
            events = detector.update(frame_idx, [(tid, x1, y1, x2, y2)
                                                 for (x1, y1, x2, y2), tid, _ in boxes])
            for ev in events:
                anomaly_log.writerow(dict(ev, time_sec=f"{ev['t']:.2f}"))
                if ev["type"] not in report_types:
                    continue
                grid.add(grid.cell_of(ev["x"], ev["y"], w, h), frame_idx, f"A{ev['track_id']}")
                flagged[ev["track_id"]] = (frame_idx + flag_hold_f, ev["type"])
            for (x1, y1, x2, y2), tid, _ in boxes:
                exp, typ = flagged.get(tid, (-1, ""))
                if exp >= frame_idx:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_ABNORMAL, 2)
                    draw_label(frame, f"{EVENT_LABEL.get(typ, typ)} #{tid}", x1, y1, COLOR_ABNORMAL)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_VEHICLE, 1)
        else:
            # 비정상주행 차량 표시·셀 누적
            for (x1, y1, x2, y2), tid, c in track_boxes(result):
                if c not in abnormal_ids:
                    continue
                grid.add(grid.cell_of((x1 + x2) // 2, y2, w, h), frame_idx, f"A{tid}")
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_ABNORMAL, 2)
                draw_label(frame, f"{abnormal_model.names[c]} #{tid}", x1, y1, COLOR_ABNORMAL)

        # 차로 위반 차량 표시·셀 누적 (선택 모델)
        if lane_model is not None:
            lane_res = lane_model.track(result.orig_img, persist=True,
                                        tracker="bytetrack.yaml", conf=args.conf,
                                        device=args.device, verbose=False)[0]
            for (x1, y1, x2, y2), tid, c in track_boxes(lane_res):
                grid.add(grid.cell_of((x1 + x2) // 2, y2, w, h), frame_idx, f"L{tid}")
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_LANE, 2)
                draw_label(frame, f"{lane_model.names[c]} #{tid}", x1, y1, COLOR_LANE)

        # 위험 조건 충족 셀 -> 장애물 스캔
        for cell, ids in grid.due_cells(frame_idx):
            grid.mark_scanned(cell, frame_idx)
            rect = grid.cell_rect(cell, w, h, pad=args.pad)
            found = scan_cell(obstacle_model, result.orig_img, rect, hazard_ids,
                              args.obstacle_conf, args.device)
            id_str = " ".join(sorted(ids))
            if not found:
                # 장애물 미확인 -> 패스 기록
                log.writerow([frame_idx, f"{t:.2f}", "pass", f"{cell[0]}-{cell[1]}",
                              id_str, "", "", "", ""])
                continue
            # 장애물 확인 -> 위험 등록·스냅샷 저장
            grid.set_hazard(cell, frame_idx, found)
            snap = os.path.join(args.out_dir, "snapshots",
                                f"f{frame_idx:06d}_c{cell[0]}-{cell[1]}.jpg")
            cv2.imwrite(snap, result.orig_img)
            for o in found:
                log.writerow([frame_idx, f"{t:.2f}", "hazard", f"{cell[0]}-{cell[1]}",
                              id_str, o["name"], f"{o['conf']:.2f}",
                              " ".join(map(str, o["box"])), snap])

        # 셀 상태 표시 (스캔 대기 - 노랑, 위험 - 빨강)
        draw_grid(frame, rows, cols)
        for cell in list(grid.events):
            n = len(grid.vehicles(cell, frame_idx))
            if 0 < n < args.min_vehicles:
                x1, y1, x2, y2 = grid.cell_rect(cell, w, h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_SUSPECT, 1)
        for cell, (_, obstacles) in grid.active_hazards(frame_idx).items():
            x1, y1, x2, y2 = grid.cell_rect(cell, w, h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_HAZARD, 3)
            draw_label(frame, "HAZARD", x1, y1 + 20, COLOR_HAZARD)
            for o in obstacles:
                bx1, by1, bx2, by2 = o["box"]
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), COLOR_HAZARD, 2)
                draw_label(frame, f"{o['name']} {o['conf']:.2f}", bx1, by1, COLOR_HAZARD)

        # 결과 영상 저장
        if writer is None:
            out_path = os.path.join(args.out_dir, "output.mp4")
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)

        if args.show:
            cv2.imshow("hazard detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    # 궤적 방식: 영상 끝에서 확정 대기 중이던 이벤트까지 로그에 기록
    if anomaly_log is not None:
        if detector is not None:
            for ev in detector.finish(frame_idx):
                anomaly_log.writerow(dict(ev, time_sec=f"{ev['t']:.2f}"))
        anomaly_f.close()

    # 자원 해제
    if writer:
        writer.release()
    log_f.close()
    cv2.destroyAllWindows()
    print(f"저장 완료: {args.out_dir} (output.mp4, events.csv, snapshots/)")


if __name__ == "__main__":
    main()
