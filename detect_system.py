"""도로 위 위험 지점 식별 시스템 (JSON 설정 불필요).

흐름:
    1) 차량 검출·추적 (yolov8m.pt / yolov8s.pt + ByteTrack)
    2) 차로 위반 모델(lane_violation.pt) + 모션 기반 이상주행 규칙(급회피·급감속·정지) 통합 식별
    3) 동일 차량 중복 집계 방지(IoU 매칭) 후, 위반 좌표를 공간 클러스터로 누적
    4) --window 초 내 --min-vehicles 대 이상 반복 위반 지점에 동적 ROI 설정
    5) ROI 영역만 obstacle_best.pt로 스캔 -> 장애물 확인 시 빨간 ROI·경보·로그·스냅샷 저장
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

LANE_VIOLATION_KW = ("violation", "danger", "위반", "위험")
IGNORE_LANE_KW = ("normal", "정상")
IGNORE_OBSTACLE_KW = ("normal", "정상", "crack", "크랙", "manhole", "맨홀", "filled", "보수")

COLOR_ABNORMAL = (0, 165, 255)    # 모션 이상주행 - 주황
COLOR_LANE = (255, 0, 255)        # 차로 위반 모델 - 보라
COLOR_HAZARD = (0, 0, 255)        # 위험 확정 ROI / 장애물 - 빨강
COLOR_ROI_SCAN = (0, 200, 255)    # ROI 검증 스캔 중 - 주황빛 노랑
COLOR_SUSPECT = (0, 255, 255)     # 위반 누적 모니터링 - 노랑
COLOR_GRID = (180, 180, 180)
COLOR_VEHICLE = (160, 160, 160)

VEHICLE_CLASSES = [2, 3, 5, 7]    # COCO: car, motorcycle, bus, truck
MOTION_TYPES = ("swerve", "hard_brake", "stop")
EVENT_LABEL = {"swerve": "SWERVE", "hard_brake": "BRAKE", "stop": "STOP"}


def resolve_model(path_str: str | None) -> str | None:
    if not path_str or path_str.lower() in ("none", "off", "false"):
        return None
    for p in (Path(path_str), ROOT / path_str):
        if p.exists():
            return str(p)
    return path_str


def pick_class_ids(names: dict[int, str], manual: str | None,
                   include: tuple[str, ...] = (), exclude: tuple[str, ...] = ()) -> set[int]:
    """수동 지정 또는 포함/제외 키워드 기준으로 모델 클래스 ID 필터링."""
    if manual:
        wanted = {s.strip() for s in manual.split(",") if s.strip()}
        return {i for i, n in names.items() if n in wanted}
    if include:
        matched = {i for i, n in names.items() if any(k in n.lower() for k in include)}
        if matched or not exclude:
            return matched
    return {i for i, n in names.items() if not any(k in n.lower() for k in exclude)}


def parse_args():
    def_obs = str(ROOT / "obstacle_best.pt") if (ROOT / "obstacle_best.pt").exists() else None
    def_lane = str(ROOT / "lane_violation.pt") if (ROOT / "lane_violation.pt").exists() else None

    ap = argparse.ArgumentParser(description="차로 위반 + 모션 규칙 기반 동적 ROI 도로 장애물 식별 시스템")
    ap.add_argument("--source", required=True, help="영상 경로 또는 웹캠 번호")
    ap.add_argument("--vehicle-model", default="yolov8m.pt", help="차량 추적 모델 (yolov8m.pt | yolov8s.pt)")
    ap.add_argument("--vehicle-conf", type=float, default=0.15, help="차량 검출 신뢰도")
    ap.add_argument("--lane-model", default=def_lane, help="차로 위반 모델(.pt), 끄려면 none")
    ap.add_argument("--obstacle-model", default=def_obs, required=def_obs is None, help="도로장애물 모델(.pt)")
    ap.add_argument("--anomaly-types", default=",".join(MOTION_TYPES), help="ROI 누적에 쓸 모션 규칙(swerve,hard_brake,stop)")
    ap.add_argument("--lane-classes", default=None)
    ap.add_argument("--obstacle-classes", default=None)
    ap.add_argument("--out-dir", default="runs/detect_system")
    ap.add_argument("--grid", default="4x6")
    ap.add_argument("--window", type=float, default=5.0, help="반복 위반 누적 시간(초)")
    ap.add_argument("--min-vehicles", type=int, default=3, help="ROI 설정 최소 위반 차량 수")
    ap.add_argument("--cooldown", type=float, default=3.0, help="동일 지점 재스캔 대기(초)")
    ap.add_argument("--hold", type=float, default=3.0, help="위험 표시 유지(초)")
    ap.add_argument("--flag-hold", type=float, default=2.0, help="이상주행 차량 박스 유지(초)")
    ap.add_argument("--pad", type=float, default=0.5, help="ROI 확장 비율")
    ap.add_argument("--roi-radius", type=float, default=0.0, help="위반 지점 클러스터 반경(px, 0=자동)")
    ap.add_argument("--roi-scan-sec", type=float, default=1.5, help="ROI 검증 스캔 유지(초)")
    ap.add_argument("--roi-scan-stride", type=int, default=3, help="ROI 스캔 프레임 간격")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--obstacle-conf", type=float, default=0.3)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--show", action="store_true")
    return ap.parse_args()


def get_fps(source) -> float:
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    cap.release()
    return float(fps) if fps and fps > 1 else 30.0


def match_vehicle_id(box, vehicle_boxes, iou_thresh: float = 0.4) -> str | None:
    """차로 위반 박스와 차량 추적 박스(ByteTrack)를 IoU로 매칭해 통합 ID 반환."""
    best_iou, best_tid = iou_thresh, None
    bx1, by1, bx2, by2 = box
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    for (vx1, vy1, vx2, vy2), tid, _ in vehicle_boxes:
        inter = max(0, min(bx2, vx2) - max(bx1, vx1)) * max(0, min(by2, vy2) - max(by1, vy1))
        if inter <= 0:
            continue
        iou = inter / float(area_b + max(1, (vx2 - vx1) * (vy2 - vy1)) - inter)
        if iou >= best_iou:
            best_iou, best_tid = iou, int(tid)
    return f"V{best_tid}" if best_tid is not None else None


@dataclass
class _MotionTrack:
    hist: deque
    widths: deque
    heights: deque
    speeds: deque
    speed: float = np.nan
    v_lat: float = np.nan
    stop_since: int | None = None
    stop_reported: bool = False
    last_event: dict[str, int] = field(default_factory=dict)
    last_seen: int = 0


class MotionRuleDetector:
    """차선 JSON 없이 차량 궤적만으로 급회피(swerve)·급감속(hard_brake)·정지(stop) 판정.

    - 원근 보정: 횡방향은 추정 차로폭(2*박스폭), 종방향은 차 길이(박스높이) 기준
    - 급회피: 이전 진행 방향 벡터 대비 최근 0.4초 횡방향 이탈 속도로 계산
    - 정체 억제: 화면 차량의 절반 이상이 느리면 급감속·정지 판정 중지
    """

    def __init__(self, fps: float, frame_wh: tuple[int, int]):
        self.fps = float(fps)
        self.w, self.h = frame_wh
        self._vel_f = max(2, round(1.0 * self.fps))
        self._base_f = max(4, round(1.5 * self.fps))
        self._recent_f = max(2, round(0.4 * self.fps))
        self._brake_f = 1.0 * self.fps
        self._stop_f = 2.0 * self.fps
        self._gap_f = 2.0 * self.fps
        self._hold_f = 2.0 * self.fps
        self._maxlen = int(max(self._base_f, self._brake_f) + 4)
        self.tracks: dict[int, _MotionTrack] = {}
        self.congested_until = -1

    def update(self, frame_idx: int, boxes) -> list[dict]:
        for tid, x1, y1, x2, y2 in boxes:
            m = self.tracks.get(tid)
            if m is None:
                m = self.tracks[tid] = _MotionTrack(
                    deque(maxlen=self._maxlen), deque(maxlen=self._maxlen),
                    deque(maxlen=self._maxlen), deque(maxlen=self._maxlen),
                )
            m.last_seen = frame_idx
            m.speed = m.v_lat = np.nan
            if x1 <= 3 or y1 <= 3 or x2 >= self.w - 3 or y2 >= self.h - 3:
                continue

            cx, cy = (x1 + x2) / 2.0, y2 - 0.3 * (y2 - y1)
            m.hist.append((frame_idx, cx, cy))
            m.widths.append(max(float(x2 - x1), 1.0))
            m.heights.append(max(float(y2 - y1), 1.0))

            win = [r for r in m.hist if frame_idx - r[0] < self._vel_f]
            if len(win) < 3 or win[-1][0] - win[0][0] < self._vel_f * 0.6:
                continue

            pts = np.asarray(win, dtype=float)
            dt_total = (pts[-1, 0] - pts[0, 0]) / self.fps
            mv = pts[-1, 1:3] - pts[0, 1:3]
            v_long = float(np.hypot(*mv) / dt_total) / float(np.median(list(m.heights)[-len(win):]))

            # 직전 기준 진행 방향(이전 구간) 대비 최근 구간의 횡방향 이탈 속도로 급회피 계산
            v_lat = np.nan
            lat_scale = 2.0 * float(np.median(list(m.widths)[-len(win):]))
            if lat_scale >= 60.0 and len(m.hist) >= 4:
                all_pts = np.asarray(m.hist, dtype=float)
                split_f = frame_idx - self._recent_f
                prev_pts = all_pts[all_pts[:, 0] <= split_f]
                now_pts = all_pts[all_pts[:, 0] >= split_f]
                if len(prev_pts) >= 2 and len(now_pts) >= 2 and now_pts[-1, 0] > now_pts[0, 0]:
                    base_mv = prev_pts[-1, 1:3] - prev_pts[0, 1:3]
                    base_n = float(np.hypot(*base_mv))
                    if base_n >= 5.0:
                        tan = base_mv / base_n
                        now_v = (now_pts[-1, 1:3] - now_pts[0, 1:3]) / ((now_pts[-1, 0] - now_pts[0, 0]) / self.fps)
                        v_lat = float(abs(tan[0] * now_v[1] - tan[1] * now_v[0])) / lat_scale

            m.v_lat = v_lat
            m.speed = float(np.hypot(v_long, 0.0 if np.isnan(v_lat) else 0.5 * v_lat))
            m.speeds.append((frame_idx, m.speed))

        sp = [m.speed for m in self.tracks.values() if m.last_seen == frame_idx and np.isfinite(m.speed)]
        if len(sp) >= 3 and np.mean(np.array(sp) < 0.8) >= 0.5:
            self.congested_until = frame_idx + self._hold_f
        congested = frame_idx <= self.congested_until

        events = []
        for tid, m in list(self.tracks.items()):
            if frame_idx - m.last_seen > self.fps:
                del self.tracks[tid]
                continue
            if m.last_seen != frame_idx or not np.isfinite(m.speed):
                continue
            _, x, y = m.hist[-1]

            if np.isfinite(m.v_lat) and m.v_lat >= 0.6:
                events += self._emit(m, "swerve", tid, frame_idx, x, y, v_lat=round(m.v_lat, 2))

            recent = [v for f, v in m.speeds if frame_idx - f <= self._brake_f]
            vmax = max(recent) if recent else 0.0
            drop = vmax - m.speed
            if not congested and vmax >= 1.5 and drop >= 2.0 and drop >= 0.5 * vmax:
                events += self._emit(m, "hard_brake", tid, frame_idx, x, y,
                                     speed_before=round(vmax, 2), speed_now=round(m.speed, 2))

            if m.speed < 0.25:
                if m.stop_since is None:
                    m.stop_since, m.stop_reported = frame_idx, False
                dur = frame_idx - m.stop_since
                if not m.stop_reported and not congested and dur >= self._stop_f:
                    m.stop_reported = True
                    events += self._emit(m, "stop", tid, frame_idx, x, y, stopped_s=round(dur / self.fps, 1))
            elif m.speed > 0.5:
                m.stop_since = None

        return events

    def _emit(self, m: _MotionTrack, typ: str, tid: int, frame_idx: int, x: float, y: float, **extra) -> list[dict]:
        if frame_idx - m.last_event.get(typ, -10**9) < self._gap_f:
            return []
        m.last_event[typ] = frame_idx
        return [{"type": typ, "track_id": tid, "frame": frame_idx, "t": frame_idx / self.fps, "x": x, "y": y, **extra}]


@dataclass
class ViolationCluster:
    cid: int
    cx: float
    cy: float
    vehicles: dict[str, tuple[int, float, float]] = field(default_factory=dict)
    scan_until: int = -1
    last_scan: int = -1
    cooldown_until: int = -1
    hazard_until: int = -1
    obstacles: list[dict] = field(default_factory=list)
    roi: tuple[int, int, int, int] | None = None
    hit: bool = False
    pending_pass: bool = False
    trigger_ids: list[str] = field(default_factory=list)


class HotspotROIManager:
    """지속·반복 위반 지점 클러스터링 및 동적 ROI 관리."""

    def __init__(self, rows: int, cols: int, window_f: float, min_vehicles: int,
                 cooldown_f: float, hold_f: float, scan_f: float, pad: float, radius_px: float = 0.0):
        self.rows, self.cols = rows, cols
        self.window_f, self.min_vehicles = window_f, min_vehicles
        self.cooldown_f, self.hold_f, self.scan_f = cooldown_f, hold_f, scan_f
        self.pad, self.radius_px = pad, radius_px
        self.clusters: list[ViolationCluster] = []
        self._next_id = 1

    def radius(self, w: int, h: int) -> float:
        return self.radius_px if self.radius_px > 0 else max(w / self.cols, h / self.rows) * 0.75

    def cell_of(self, x: float, y: float, w: int, h: int) -> tuple[int, int]:
        return min(max(0, int(y * self.rows / h)), self.rows - 1), min(max(0, int(x * self.cols / w)), self.cols - 1)

    def _prune(self, cl: ViolationCluster, frame_idx: int) -> None:
        cl.vehicles = {k: v for k, v in cl.vehicles.items() if frame_idx - v[0] <= self.window_f}
        if cl.vehicles:
            cl.cx = sum(v[1] for v in cl.vehicles.values()) / len(cl.vehicles)
            cl.cy = sum(v[2] for v in cl.vehicles.values()) / len(cl.vehicles)

    def _roi_rect(self, cl: ViolationCluster, w: int, h: int) -> tuple[int, int, int, int]:
        pts = [(v[1], v[2]) for v in cl.vehicles.values()] or [(cl.cx, cl.cy)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        sw, sh = max(w / self.cols, max(xs) - min(xs)), max(h / self.rows, max(ys) - min(ys))
        cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
        px, py = sw * self.pad, sh * self.pad
        return (max(0, int(cx - sw / 2 - px)), max(0, int(cy - sh / 2 - py * 0.8)),
                min(w, int(cx + sw / 2 + px)), min(h, int(cy + sh / 2 + py * 1.2)))

    def add_event(self, frame_idx: int, vid: str, x: float, y: float, w: int, h: int) -> None:
        best_cl, best_d = None, self.radius(w, h)
        for cl in self.clusters:
            self._prune(cl, frame_idx)
            if not cl.vehicles and frame_idx > cl.scan_until and frame_idx > cl.hazard_until:
                continue
            d = math.hypot(cl.cx - x, cl.cy - y)
            if d <= best_d:
                best_d, best_cl = d, cl
        if best_cl is None:
            best_cl = ViolationCluster(self._next_id, x, y)
            self._next_id += 1
            self.clusters.append(best_cl)
        best_cl.vehicles[vid] = (frame_idx, x, y)
        self._prune(best_cl, frame_idx)

    def step(self, frame_idx: int, w: int, h: int, stride: int):
        scans, passes = [], []
        rad = self.radius(w, h)
        alive = []
        for cl in self.clusters:
            self._prune(cl, frame_idx)
            if cl.vehicles or frame_idx <= max(cl.scan_until, cl.hazard_until, cl.cooldown_until):
                alive.append(cl)
        self.clusters = alive

        for cl in self.clusters:
            if cl.pending_pass and frame_idx > cl.scan_until:
                cl.pending_pass = False
                if not cl.hit:
                    cl.cooldown_until = int(frame_idx + self.cooldown_f)
                    passes.append(cl)
            vids = sorted(cl.vehicles)
            if len(vids) >= self.min_vehicles and frame_idx > cl.scan_until and frame_idx >= cl.cooldown_until:
                busy = any(
                    o is not cl and frame_idx <= max(o.scan_until, o.cooldown_until, o.hazard_until)
                    and math.hypot(o.cx - cl.cx, o.cy - cl.cy) < rad for o in self.clusters
                )
                if not busy:
                    cl.roi = self._roi_rect(cl, w, h)
                    cl.scan_until = int(frame_idx + max(1, self.scan_f))
                    cl.last_scan, cl.hit, cl.pending_pass, cl.trigger_ids = -10**9, False, True, vids
            if frame_idx <= cl.scan_until and cl.roi is not None:
                if cl.vehicles:
                    cl.roi = self._roi_rect(cl, w, h)
                if frame_idx - cl.last_scan >= max(1, stride):
                    cl.last_scan = frame_idx
                    scans.append((cl, cl.roi))
        return scans, passes

    def confirm_hazard(self, cl: ViolationCluster, frame_idx: int, obstacles: list[dict]) -> None:
        cl.hit, cl.pending_pass, cl.scan_until = True, False, -1
        cl.cooldown_until = int(frame_idx + self.cooldown_f)
        cl.hazard_until = int(frame_idx + self.hold_f)
        cl.obstacles = obstacles


def scan_roi(model: YOLO, frame: np.ndarray, rect: tuple[int, int, int, int],
             hazard_ids: set[int], conf: float, device: str) -> list[dict]:
    x1, y1, x2, y2 = rect
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return []
    res = model.predict(crop, conf=conf, device=device, half=device != "cpu", verbose=False)[0]
    if res.boxes is None:
        return []
    return [
        {"name": res.names[int(c)], "conf": float(s),
         "box": (int(bx1 + x1), int(by1 + y1), int(bx2 + x1), int(by2 + y1))}
        for (bx1, by1, bx2, by2), c, s in zip(
            res.boxes.xyxy.cpu().numpy().astype(int),
            res.boxes.cls.cpu().numpy().astype(int),
            res.boxes.conf.cpu().numpy(),
        ) if int(c) in hazard_ids
    ]


def draw_label(frame, text: str, x: int, y: int, color, fg=(0, 0, 0)) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    yt = max(th + 6, y)
    cv2.rectangle(frame, (x, yt - th - 6), (x + tw + 6, yt), color, -1)
    cv2.putText(frame, text, (x + 3, yt - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, fg, 1, cv2.LINE_AA)


def track_boxes(result):
    b = result.boxes
    if b is None or b.id is None:
        return []
    return list(zip(b.xyxy.cpu().numpy().astype(int), b.id.cpu().numpy().astype(int), b.cls.cpu().numpy().astype(int)))


def draw_rois(frame, mgr: HotspotROIManager, rows: int, cols: int, frame_idx: int, min_v: int) -> None:
    h, w = frame.shape[:2]
    for r in range(1, rows):
        cv2.line(frame, (0, h * r // rows), (w, h * r // rows), COLOR_GRID, 1)
    for c in range(1, cols):
        cv2.line(frame, (w * c // cols, 0), (w * c // cols, h), COLOR_GRID, 1)

    has_hazard = False
    for cl in mgr.clusters:
        nv = len(cl.vehicles)
        if frame_idx <= cl.hazard_until and cl.roi:
            has_hazard = True
            rx1, ry1, rx2, ry2 = cl.roi
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), COLOR_HAZARD, 3)
            draw_label(frame, f"HAZARD ROI #{cl.cid} ({len(cl.trigger_ids)}v)", rx1, ry1 + 20, COLOR_HAZARD, (255, 255, 255))
            for o in cl.obstacles:
                bx1, by1, bx2, by2 = o["box"]
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), COLOR_HAZARD, 2)
                draw_label(frame, f"{o['name']} {o['conf']:.2f}", bx1, by1, COLOR_HAZARD, (255, 255, 255))
        elif frame_idx <= cl.scan_until and cl.roi:
            rx1, ry1, rx2, ry2 = cl.roi
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), COLOR_ROI_SCAN, 2)
            draw_label(frame, f"ROI SCAN #{cl.cid} ({nv}/{min_v})", rx1, ry1 + 20, COLOR_ROI_SCAN)
        elif 0 < nv < min_v:
            r = int(mgr.radius(w, h) * 0.6)
            cx, cy = int(cl.cx), int(cl.cy)
            x1, y1, x2, y2 = max(0, cx - r), max(0, cy - r), min(w, cx + r), min(h, cy + r)
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_SUSPECT, 1)
            draw_label(frame, f"HOTSPOT {nv}/{min_v}", x1, max(20, y1), COLOR_SUSPECT)
    if has_hazard:
        cv2.rectangle(frame, (0, 0), (w, 36), (0, 0, 200), -1)
        cv2.putText(frame, "ALERT: ROAD HAZARD DETECTED IN VIOLATION ROI", (12, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    args = parse_args()
    rows, cols = (int(v) for v in args.grid.lower().split("x"))
    source = int(args.source) if args.source.isdigit() else args.source
    os.makedirs(os.path.join(args.out_dir, "snapshots"), exist_ok=True)

    veh_path = resolve_model(args.vehicle_model)
    obs_path = resolve_model(args.obstacle_model)
    lane_path = resolve_model(args.lane_model)
    if not obs_path or not Path(obs_path).exists():
        raise FileNotFoundError(f"장애물 모델(.pt)을 찾을 수 없습니다: {args.obstacle_model}")

    veh_model = YOLO(veh_path)
    obs_model = YOLO(obs_path)
    lane_model = YOLO(lane_path) if lane_path else None

    hazard_ids = pick_class_ids(obs_model.names, args.obstacle_classes, exclude=IGNORE_OBSTACLE_KW)
    lane_ids = pick_class_ids(lane_model.names, args.lane_classes, include=LANE_VIOLATION_KW, exclude=IGNORE_LANE_KW) if lane_model else set()
    report_types = {s.strip() for s in args.anomaly_types.split(",") if s.strip()}

    print(f"디바이스: {args.device} | 차량 추적: {veh_path} | 모션 규칙: {sorted(report_types)}")
    if lane_model:
        print(f"차로 위반 모델: {lane_path} -> {[lane_model.names[i] for i in sorted(lane_ids)]}")
    print(f"장애물 모델: {obs_path} -> {[obs_model.names[i] for i in sorted(hazard_ids)]}")

    fps = get_fps(source)
    mgr = HotspotROIManager(rows, cols, args.window * fps, args.min_vehicles,
                            args.cooldown * fps, args.hold * fps, args.roi_scan_sec * fps, args.pad, args.roi_radius)

    alerts_path = os.path.join(args.out_dir, "alerts.json")
    alerts: list[dict] = []
    Path(alerts_path).write_text("[]", encoding="utf-8")

    log_f = open(os.path.join(args.out_dir, "events.csv"), "w", newline="", encoding="utf-8-sig")
    log = csv.writer(log_f)
    log.writerow(["frame", "time_sec", "event", "cell", "vehicle_ids", "obstacle", "conf", "box", "snapshot", "roi_box"])

    motion_f = open(os.path.join(args.out_dir, "motion_events.csv"), "w", newline="", encoding="utf-8-sig")
    motion_log = csv.DictWriter(motion_f, extrasaction="ignore",
                                fieldnames=["frame", "time_sec", "track_id", "type", "x", "y", "v_lat", "speed_before", "speed_now", "stopped_s"])
    motion_log.writeheader()

    half = args.device != "cpu"
    stream = veh_model.track(source=source, stream=True, persist=True, tracker="bytetrack.yaml",
                             classes=VEHICLE_CLASSES, conf=args.vehicle_conf, device=args.device, half=half, verbose=False)

    writer = motion_det = None
    flagged: dict[int, tuple[float, str]] = {}
    flag_hold_f, frame_idx = args.flag_hold * fps, -1

    for result in stream:
        frame_idx += 1
        frame = result.orig_img.copy()
        h, w = frame.shape[:2]
        t = frame_idx / fps
        if motion_det is None:
            motion_det = MotionRuleDetector(fps, (w, h))

        vboxes = track_boxes(result)
        for ev in motion_det.update(frame_idx, [(tid, x1, y1, x2, y2) for (x1, y1, x2, y2), tid, _ in vboxes]):
            motion_log.writerow(dict(ev, time_sec=f"{ev['t']:.2f}"))
            if ev["type"] in report_types:
                mgr.add_event(frame_idx, f"V{ev['track_id']}", ev["x"], ev["y"], w, h)
                flagged[ev["track_id"]] = (frame_idx + flag_hold_f, ev["type"])

        for (x1, y1, x2, y2), tid, _ in vboxes:
            exp, typ = flagged.get(tid, (-1, ""))
            if exp >= frame_idx:
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_ABNORMAL, 2)
                draw_label(frame, f"{EVENT_LABEL.get(typ, typ)} #{tid}", x1, y1, COLOR_ABNORMAL)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_VEHICLE, 1)

        if lane_model is not None:
            lres = lane_model.track(result.orig_img, persist=True, tracker="bytetrack.yaml",
                                    conf=args.conf, device=args.device, half=half, verbose=False)[0]
            for (x1, y1, x2, y2), tid, c in track_boxes(lres):
                if int(c) not in lane_ids:
                    continue
                uid = match_vehicle_id((int(x1), int(y1), int(x2), int(y2)), vboxes) or f"L{tid}"
                mgr.add_event(frame_idx, uid, (x1 + x2) / 2.0, float(y2), w, h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_LANE, 2)
                draw_label(frame, f"{lane_model.names[int(c)]} {uid}", x1, y1, COLOR_LANE)

        scans, passes = mgr.step(frame_idx, w, h, args.roi_scan_stride)
        for cl in passes:
            cell = mgr.cell_of(cl.cx, cl.cy, w, h)
            log.writerow([frame_idx, f"{t:.2f}", "pass", f"{cell[0]}-{cell[1]}", " ".join(cl.trigger_ids), "", "", "", "", " ".join(map(str, cl.roi or []))])

        for cl, roi in scans:
            found = scan_roi(obs_model, result.orig_img, roi, hazard_ids, args.obstacle_conf, args.device)
            if not found:
                continue
            mgr.confirm_hazard(cl, frame_idx, found)
            cell = mgr.cell_of(cl.cx, cl.cy, w, h)
            snap = os.path.join(args.out_dir, "snapshots", f"f{frame_idx:06d}_roi{cl.cid}.jpg")
            cv2.imwrite(snap, result.orig_img)
            roi_str = " ".join(map(str, roi))
            for o in found:
                log.writerow([frame_idx, f"{t:.2f}", "hazard", f"{cell[0]}-{cell[1]}", " ".join(cl.trigger_ids),
                              o["name"], f"{o['conf']:.2f}", " ".join(map(str, o["box"])), snap, roi_str])
            print(f"[ALERT] frame={frame_idx} ({t:.2f}s) | cell={cell[0]}-{cell[1]} | ROI={roi} | vehicles={','.join(cl.trigger_ids)}")
            alerts.append({"frame": frame_idx, "time_sec": round(t, 2), "cell": f"{cell[0]}-{cell[1]}", "roi_box": list(roi),
                           "vehicle_ids": cl.trigger_ids, "obstacles": [{"name": o["name"], "conf": round(o["conf"], 4), "box": list(o["box"])} for o in found], "snapshot": snap})
            Path(alerts_path).write_text(json.dumps(alerts, ensure_ascii=False, indent=2), encoding="utf-8")

        draw_rois(frame, mgr, rows, cols, frame_idx, args.min_vehicles)
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(args.out_dir, "output.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
        if args.show:
            cv2.imshow("hazard detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    motion_f.close()
    log_f.close()
    cv2.destroyAllWindows()
    print(f"저장 완료: {args.out_dir} (output.mp4, events.csv, motion_events.csv, alerts.json, snapshots/)")


if __name__ == "__main__":
    main()
