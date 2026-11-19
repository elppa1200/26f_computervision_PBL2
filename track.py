"""YOLO 객체 인식 + 고유 ID 추적 + 보행자 이동 궤적 시각화.

사용법:
    python track.py --source video.mp4 --output out.mp4 [--show]
    python track.py --source 0            # 웹캠
"""
import argparse
from collections import defaultdict, deque

import cv2
import torch
from ultralytics import YOLO

# COCO 클래스 id -> (표시 이름, BGR 색상)
CLASSES = {
    0: ("pedestrian", (0, 255, 0)),
    1: ("bicycle", (255, 255, 0)),
    2: ("car", (255, 0, 0)),
    3: ("motorcycle", (255, 0, 255)),
    5: ("bus", (0, 165, 255)),
    7: ("truck", (0, 0, 255)),
}
PEDESTRIAN = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="영상 파일 경로 또는 웹캠 번호")
    ap.add_argument("--model", default="yolov8m.pt")
    ap.add_argument("--output", default="output.mp4")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--trail", type=int, default=60, help="궤적 최대 길이(프레임)")
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu",
                    help="기본: CUDA 가능하면 0(GPU), 아니면 cpu")
    ap.add_argument("--show", action="store_true", help="실시간 창 표시 (q로 종료)")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.model)

    trails = defaultdict(lambda: deque(maxlen=args.trail))  # 보행자 ID별 중심점 기록
    writer = None

    # persist=True + ByteTrack: 프레임 간 동일 객체에 같은 ID 유지
    stream = model.track(
        source=source,
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        classes=list(CLASSES),
        conf=args.conf,
        device=args.device,
        half=args.device != "cpu",  # GPU에서 FP16 추론 (속도/VRAM 절약)
        verbose=False,
    )

    for result in stream:
        frame = result.orig_img.copy()
        boxes = result.boxes

        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int)
            clss = boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), tid, c in zip(xyxy, ids, clss):
                name, color = CLASSES[c]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{name} #{tid}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

                # 보행자만 궤적 기록 (발 위치 = bbox 하단 중앙)
                if c == PEDESTRIAN:
                    trails[tid].append(((x1 + x2) // 2, y2))

        # 보행자 궤적 그리기 (오래된 구간일수록 가늘게)
        for tid, pts in trails.items():
            if len(pts) < 2:
                continue
            for i in range(1, len(pts)):
                thickness = max(1, int(3 * i / len(pts)))
                cv2.line(frame, pts[i - 1], pts[i], CLASSES[PEDESTRIAN][1], thickness)

        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        writer.write(frame)

        if args.show:
            cv2.imshow("YOLO tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"저장 완료: {args.output}")


if __name__ == "__main__":
    main()
