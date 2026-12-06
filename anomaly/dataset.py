"""AI Hub '국도 CCTV 영상을 통한 비정상주행 판별 데이터'(dataSetSn=71566) 라벨 로더.

데이터 구조 (VL.zip / TL.zip 또는 압축을 푼 폴더 모두 지원):
    {정상|비정상}/{NN.시나리오명}/{클립ID}/{클립ID}_{프레임번호}.json

- 클립 1개 = 이상주행 이벤트 1건을 10fps로 잘라 낸 프레임 묶음
- 프레임 JSON 1개 = 차량 bbox + 차선 폴리라인 + 메타정보
- 객체 id는 프레임마다 다시 매겨지므로 추적 ID로 쓸 수 없다 (궤적 연결은 별도 모듈에서)
- 이벤트 차량 외의 객체는 모두 DrivingType="정상"이다 (데이터 설명서 기준)

사용 예:
    python -m anomaly.dataset "VL.zip 경로" --summary
    python -m anomaly.dataset "VL.zip 경로" --export cache/VL
"""
from __future__ import annotations

import argparse
import json
import re
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 라벨 값 정의 (데이터 설명서 v1.1 '4-1-3 DrivingType' 항목)
# ---------------------------------------------------------------------------
DRIVING_TYPE_TO_CODE = {
    "방향지시등 이행": "n1",
    "실선구간 정상주행": "n2",
    "동시 차로 정상 변경": "n3",
    "차선 물지 않음": "n4",
    "2개 차로 연속 정상 변경": "n5",
    "정체구간 정상주행": "n6",
    "안전거리 확보 차선 변경": "n7",
    "정상": "n8",  # 이벤트 차량이 아닌 일반 차량
    "방향지시등 불이행": "an1",
    "실선구간 차로변경": "an2",
    "동시 차로 변경": "an3",
    "차선 물기": "an4",
    "2개 차로 연속 변경": "an5",
    "정체구간 차선변경": "an6",
    "안전거리 미확보 차선 변경": "an7",
}
# 라벨마다 띄어쓰기가 조금씩 달라서 공백을 지운 문자열로 매칭한다
_DT_NORMALIZED = {k.replace(" ", ""): v for k, v in DRIVING_TYPE_TO_CODE.items()}

CODE_TO_NAME = {
    "n1": "방향지시등 이행 차선변경", "n2": "실선구간 정상주행", "n3": "정상 차로변경",
    "n4": "차선 물지 않음", "n5": "2개 차로 연속 정상 변경", "n6": "정체구간 정상주행",
    "n7": "안전거리 확보 차선변경", "n8": "정상(비이벤트)",
    "an1": "방향지시등 불이행", "an2": "실선구간 차로변경", "an3": "동시 차로변경",
    "an4": "차선 물기", "an5": "2개 차로 연속 변경", "an6": "정체구간 차선변경",
    "an7": "안전거리 미확보 차선변경",
}

_CLIP_CODE_RE = re.compile(r"_(an\d|n\d)_")      # 클립ID 안의 시나리오 코드 (예: ..._an2_011_03)
_FRAME_NO_RE = re.compile(r"_(\d+)\.json$")       # 파일명 끝의 프레임 번호


def driving_type_code(driving_type: str) -> str:
    """DrivingType 한글 값을 코드(n1~n8, an1~an7)로 바꾼다. 모르는 값이면 'unknown'."""
    return _DT_NORMALIZED.get(str(driving_type).replace(" ", ""), "unknown")


def weather_group(weather: str | None) -> str:
    """날씨를 실험용 3그룹(clear/cloudy/rain)으로 묶는다."""
    if not weather:
        return "unknown"
    if "비" in weather:
        return "rain"
    return {"맑음": "clear", "흐림": "cloudy"}.get(weather, "unknown")


def _to_float(v) -> float | None:
    """'20.43' 같은 문자열과 숫자가 섞여 있어서 float으로 통일한다."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 데이터 구조
# ---------------------------------------------------------------------------
@dataclass
class Obj:
    """한 프레임 안의 차량 1대."""
    frame: int
    obj_id: int            # 프레임 내부 번호 (프레임 간 연결 X)
    x: float               # bbox 좌상단 x
    y: float               # bbox 좌상단 y
    w: float
    h: float
    driving_type: str      # 원본 한글 라벨
    code: str              # n1~n8 / an1~an7
    category: str          # 차종 (승용차, SUV, 트럭 1t ...)
    left_line: str         # 차량 왼쪽 차선 ID (예: 'L10') → 차로변경 정답으로 사용 가능
    safety: int            # 0: 안전거리 확보, 1: 미확보
    invisible: bool        # 비식별(가려짐 등) 여부

    @property
    def is_event(self) -> bool:
        """이벤트 차량(정상 비이벤트 'n8'이 아닌 차량)인지."""
        return self.code not in ("n8", "unknown")

    @property
    def foot(self) -> tuple[float, float]:
        """바퀴가 닿는 위치 = bbox 하단 중앙. 궤적 계산에 쓴다."""
        return self.x + self.w / 2, self.y + self.h


@dataclass
class Lane:
    """차선 1개 (폴리라인)."""
    line_id: int
    line_type: str         # '실선' / '점선'
    color: str             # '백색' / '황색'
    points: np.ndarray     # (N, 2) 픽셀 좌표

    @property
    def is_solid(self) -> bool:
        return self.line_type == "실선"


@dataclass
class Frame:
    index: int                                   # 파일명 기준 프레임 번호 (1부터)
    objects: list[Obj]
    lanes: list[Lane]
    winkers: list[dict] = field(default_factory=list)   # 방향지시등 bbox (비정상 차량만)


@dataclass
class ClipMeta:
    cctv_id: str
    fps: int
    date: str
    time: str
    weather: str
    weather_group: str
    road_name: str
    road_pattern: list[str]
    road_type: list[str]
    lines: int | None
    direction: str
    road_significant: list[str]
    day: str
    event_start: float | None
    event_stop: float | None
    visibility: float | None

    @staticmethod
    def from_json(m: dict) -> "ClipMeta":
        # 'visibility'가 'visivility'로 오타 난 파일이 섞여 있다
        vis = m.get("visibility", m.get("visivility"))
        return ClipMeta(
            cctv_id=str(m.get("cctvID", "")),
            fps=int(_to_float(m.get("fpsNumber")) or 10),
            date=str(m.get("created", "")),
            time=str(m.get("time", "")),
            weather=str(m.get("weather", "")),
            weather_group=weather_group(m.get("weather")),
            road_name=str(m.get("roadName", "")),
            road_pattern=list(m.get("roadPattern") or []),
            road_type=list(m.get("roadType") or []),
            lines=m.get("lines"),
            direction=str(m.get("direction", "")),
            road_significant=list(m.get("roadSignificant") or []),
            day=str(m.get("day", "")),
            event_start=_to_float(m.get("eventstart")),
            event_stop=_to_float(m.get("eventstop")),
            visibility=_to_float(vis),
        )


@dataclass
class Clip:
    clip_id: str
    label: str            # 'normal' / 'abnormal' (최상위 폴더 기준)
    scenario: str         # 시나리오 폴더명 (예: '02.실선구간 차선변경')
    scenario_code: str    # 클립ID의 코드 (예: 'an2')
    width: int
    height: int
    meta: ClipMeta
    frames: list[Frame]

    @property
    def lanes(self) -> list[Lane]:
        """대표 차선 = 첫 프레임의 차선. (고정 CCTV라 클립 안에서는 거의 같다)"""
        return self.frames[0].lanes if self.frames else []

    def objects_df(self) -> pd.DataFrame:
        """클립의 모든 차량을 표 한 장으로 (프레임별 1행)."""
        rows = []
        for fr in self.frames:
            for o in fr.objects:
                fx, fy = o.foot
                rows.append({
                    "clip_id": self.clip_id, "frame": fr.index, "t": (fr.index - 1) / self.meta.fps,
                    "obj_id": o.obj_id, "x1": o.x, "y1": o.y, "x2": o.x + o.w, "y2": o.y + o.h,
                    "foot_x": fx, "foot_y": fy, "category": o.category,
                    "driving_type": o.driving_type, "code": o.code, "is_event": o.is_event,
                    "left_line": o.left_line, "safety": o.safety, "invisible": o.invisible,
                })
        return pd.DataFrame(rows)

    def lanes_df(self) -> pd.DataFrame:
        """대표 차선을 (차선, 점) 단위 표로."""
        rows = []
        for ln in self.lanes:
            for k, (px, py) in enumerate(ln.points):
                rows.append({"clip_id": self.clip_id, "line_id": ln.line_id, "line_type": ln.line_type,
                             "color": ln.color, "pt": k, "x": float(px), "y": float(py)})
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 파일 읽기: zip과 폴더를 같은 방식으로 다루기
# ---------------------------------------------------------------------------
class _LabelSource:
    """zip 파일(압축 해제 없이) 또는 일반 폴더에서 JSON을 읽는다."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._zip: zipfile.ZipFile | None = None
        self._names: dict[str, str] = {}   # 표시용 경로 → 실제 경로
        if self.path.is_file() and self.path.suffix.lower() == ".zip":
            self._zip = zipfile.ZipFile(self.path)
            for info in self._zip.infolist():
                if not info.filename.endswith(".json"):
                    continue
                name = info.filename
                if not info.flag_bits & 0x800:      # UTF-8 표시가 없는 zip이면 한글이 깨지므로 cp949로 복원
                    try:
                        name = name.encode("cp437").decode("cp949")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        pass
                self._names[name] = info.filename
        elif self.path.is_dir():
            for p in self.path.rglob("*.json"):
                self._names[p.relative_to(self.path).as_posix()] = str(p)
        else:
            raise FileNotFoundError(f"zip 파일이나 폴더가 아닙니다: {self.path}")

    def names(self) -> list[str]:
        return list(self._names)

    def read(self, name: str) -> dict:
        real = self._names[name]
        raw = self._zip.read(real) if self._zip else Path(real).read_bytes()
        return json.loads(raw.decode("utf-8-sig"))   # BOM이 붙은 파일 대비


# ---------------------------------------------------------------------------
# JSON 한 개 → Frame
# ---------------------------------------------------------------------------
def parse_frame(j: dict, index: int) -> Frame:
    objects = []
    for a in j.get("annotation", []):
        bbox = a.get("bbox") or []
        if len(bbox) != 4:
            continue                                   # 좌표가 없는 객체는 버린다
        dt = a.get("DrivingType", "정상")
        objects.append(Obj(
            frame=index, obj_id=int(a.get("id", -1)),
            x=float(bbox[0]), y=float(bbox[1]), w=float(bbox[2]), h=float(bbox[3]),
            driving_type=dt, code=driving_type_code(dt),
            category=a.get("category", a.get("cartegory", "")),   # 설명서 예시에 'cartegory' 오타가 있다
            left_line=str(a.get("leftLine", "")),
            safety=int(_to_float(a.get("safetydistance")) or 0),
            invisible=str(a.get("invisible", "F")).upper() == "T",
        ))
    lanes = []
    for ln in j.get("annotationImage", []):
        pts = np.array([[p["x"], p["y"]] for p in ln.get("polyline", [])], dtype=float).reshape(-1, 2)
        if len(pts) < 2:
            continue
        lanes.append(Lane(line_id=int(ln.get("lineID", -1)), line_type=ln.get("lineType", ""),
                          color=ln.get("lineColor", ""), points=pts))
    return Frame(index=index, objects=objects, lanes=lanes, winkers=list(j.get("winker") or []))


# ---------------------------------------------------------------------------
# 데이터셋
# ---------------------------------------------------------------------------
class AbnormalDrivingDataset:
    """클립 단위로 접근하는 로더. 클립은 필요할 때만 읽는다(메모리 절약)."""

    def __init__(self, path: str | Path):
        self.src = _LabelSource(path)
        clips: dict[str, list[tuple[int, str]]] = defaultdict(list)
        self._clip_dir: dict[str, PurePosixPath] = {}
        for name in self.src.names():
            p = PurePosixPath(name)
            m = _FRAME_NO_RE.search(p.name)
            if not m:
                continue
            clip_id = p.parent.name
            clips[clip_id].append((int(m.group(1)), name))
            self._clip_dir[clip_id] = p.parent
        # 프레임 번호 순서로 정렬
        self._clips = {cid: [n for _, n in sorted(v)] for cid, v in sorted(clips.items())}

    # 기본 접근 -------------------------------------------------------------
    @property
    def clip_ids(self) -> list[str]:
        return list(self._clips)

    def __len__(self) -> int:
        return len(self._clips)

    def __iter__(self) -> Iterator[Clip]:
        for cid in self._clips:
            yield self.load_clip(cid)

    def _clip_info(self, clip_id: str) -> tuple[str, str, str]:
        """폴더 경로에서 (label, scenario, scenario_code)를 뽑는다."""
        parts = self._clip_dir[clip_id].parts
        top = parts[-3] if len(parts) >= 3 else ""
        label = "abnormal" if "비정상" in top else "normal"
        scenario = parts[-2] if len(parts) >= 2 else ""
        m = _CLIP_CODE_RE.search(clip_id + "_")
        return label, scenario, (m.group(1) if m else "unknown")

    def load_clip(self, clip_id: str) -> Clip:
        names = self._clips[clip_id]
        frames, meta, width, height = [], None, 0, 0
        for name in names:
            j = self.src.read(name)
            idx = int(_FRAME_NO_RE.search(name).group(1))
            frames.append(parse_frame(j, idx))
            if meta is None:
                meta = ClipMeta.from_json(j.get("meta", {}))
                info = j.get("imageInfo", {})
                width, height = int(info.get("width", 0)), int(info.get("height", 0))
        label, scenario, code = self._clip_info(clip_id)
        return Clip(clip_id=clip_id, label=label, scenario=scenario, scenario_code=code,
                    width=width, height=height, meta=meta, frames=frames)

    # 요약과 분할 -----------------------------------------------------------
    def summary(self, limit: int | None = None, ids: list[str] | None = None) -> pd.DataFrame:
        """클립별 한 줄 요약. 메타정보는 첫 프레임만 읽어서 빠르게 만든다. ids 를 주면 그 클립만."""
        rows = []
        items = [(c, self._clips[c]) for c in ids if c in self._clips] if ids is not None else self._clips.items()
        for k, (cid, names) in enumerate(items):
            if limit is not None and k >= limit:
                break
            j = self.src.read(names[0])
            m = ClipMeta.from_json(j.get("meta", {}))
            info = j.get("imageInfo", {})
            label, scenario, code = self._clip_info(cid)
            rows.append({
                "clip_id": cid, "label": label, "scenario": scenario, "scenario_code": code,
                "n_frames": len(names), "width": info.get("width"), "height": info.get("height"),
                "cctv_id": m.cctv_id, "date": m.date, "time": m.time, "weather": m.weather,
                "weather_group": m.weather_group, "road_name": m.road_name,
                "road_type": ",".join(m.road_type), "road_pattern": ",".join(m.road_pattern),
                "lines": m.lines, "visibility": m.visibility,
                "event_len_s": (m.event_stop - m.event_start)
                if m.event_start is not None and m.event_stop is not None else None,
            })
        return pd.DataFrame(rows)

    @staticmethod
    def split_by_cctv(summary: pd.DataFrame, ratios=(0.7, 0.15, 0.15), seed: int = 0) -> dict[str, list[str]]:
        """CCTV 단위로 train/val/test를 나눈다. 같은 카메라가 여러 세트에 섞이지 않게 해서
        '본 장면으로 시험 보는' 누수를 막는다. 클립 수 기준으로 비율을 맞춘다."""
        rng = np.random.default_rng(seed)
        counts = summary.groupby("cctv_id").size()
        cams = list(counts.index)
        rng.shuffle(cams)
        total, acc = counts.sum(), 0
        bounds = np.cumsum(ratios)[:-1] * total
        assign = {}
        for cam in cams:
            part = int(np.searchsorted(bounds, acc, side="right"))
            assign[cam] = ("train", "val", "test")[part]
            acc += counts[cam]
        out = {"train": [], "val": [], "test": []}
        for cid, cam in zip(summary["clip_id"], summary["cctv_id"]):
            out[assign[cam]].append(cid)
        return out


# ---------------------------------------------------------------------------
# 캐시 내보내기: JSON 21만 개를 표 몇 장으로 압축해 두면 이후 분석이 수 초로 끝난다
# ---------------------------------------------------------------------------
def export_tables(ds: AbnormalDrivingDataset, out_dir: str | Path, limit: int | None = None,
                  only: list[str] | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    obj_parts, lane_parts = [], []
    t0 = time.time()
    keep = set(only) if only is not None else None
    ids = [c for c in ds.clip_ids if c in keep] if keep is not None else ds.clip_ids
    ids = ids[:limit] if limit else ids
    for k, cid in enumerate(ids, 1):
        clip = ds.load_clip(cid)
        obj_parts.append(clip.objects_df())
        lane_parts.append(clip.lanes_df())
        if k % 200 == 0 or k == len(ids):
            print(f"  {k}/{len(ids)} 클립 ({time.time() - t0:.0f}s)")
    pd.concat(obj_parts, ignore_index=True).to_parquet(out / "objects.parquet", index=False)
    pd.concat(lane_parts, ignore_index=True).to_parquet(out / "lanes.parquet", index=False)
    summ = ds.summary(ids=ids)
    summ.to_csv(out / "clips.csv", index=False, encoding="utf-8-sig")
    print(f"저장 완료: {out} (objects / lanes / clips)")


def load_tables(cache_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """export_tables로 만든 캐시를 읽는다 → (objects, lanes, clips)."""
    d = Path(cache_dir)
    return (pd.read_parquet(d / "objects.parquet"), pd.read_parquet(d / "lanes.parquet"),
            pd.read_csv(d / "clips.csv", encoding="utf-8-sig"))


def _print_summary(s: pd.DataFrame) -> None:
    print(f"클립 {len(s)}개, 프레임 {int(s['n_frames'].sum())}장, CCTV {s['cctv_id'].nunique()}대")
    print("\n[시나리오별 클립 수]")
    print(s.groupby(["label", "scenario_code"]).size().unstack(0).fillna(0).astype(int))
    print("\n[날씨]", s["weather_group"].value_counts().to_dict())
    print("[해상도]", s.groupby(["width", "height"]).size().to_dict())
    print("[클립 길이(프레임)] 최소 {} / 중앙 {} / 최대 {}".format(
        s["n_frames"].min(), int(s["n_frames"].median()), s["n_frames"].max()))


def main() -> None:
    ap = argparse.ArgumentParser(description="비정상주행 라벨 로더")
    ap.add_argument("src", help="VL.zip / TL.zip 경로 또는 압축을 푼 폴더")
    ap.add_argument("--summary", action="store_true", help="클립 통계 출력 (+ clips_summary.csv 저장)")
    ap.add_argument("--export", metavar="OUT_DIR", help="objects/lanes/clips 표로 캐시 저장")
    ap.add_argument("--limit", type=int, help="앞에서 N개 클립만 (테스트용)")
    ap.add_argument("--clips", default=None, help="--export 때 이 클립들만 (클립ID 한 줄에 하나인 txt, 또는 이미지 폴더)")
    args = ap.parse_args()

    ds = AbnormalDrivingDataset(args.src)
    print(f"인덱스 완료: 클립 {len(ds)}개")
    if args.summary:
        s = ds.summary(limit=args.limit)
        _print_summary(s)
        s.to_csv("clips_summary.csv", index=False, encoding="utf-8-sig")
        split = AbnormalDrivingDataset.split_by_cctv(s)
        print("\n[CCTV 단위 분할]", {k: len(v) for k, v in split.items()})
    if args.export:
        only = None
        if args.clips:
            cp = Path(args.clips)
            only = sorted(d.name for d in cp.iterdir() if d.is_dir()) if cp.is_dir() else [l.strip() for l in cp.read_text(encoding="utf-8").splitlines() if l.strip()]
            print(f"내보낼 클립 {len(only):,}개")
        export_tables(ds, args.export, limit=args.limit, only=only)


if __name__ == "__main__":
    main()
