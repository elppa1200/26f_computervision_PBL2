"""국내 컴퓨터에서 한 번에 준비: 받은 이미지(download.tar) → 시험 영상 + YOLO 평가용 이미지.

AI Hub는 해외(코랩 서버)에서 다운로드를 막으므로, 이미지는 국내 컴퓨터에서 받아 여기서 가공하고
결과물(작은 영상·JPG)만 구글 드라이브에 올려 코랩에서 GPU로 돌린다.

    python -m anomaly.local_prepare DOWNLOAD.tar CACHE OUT

만드는 것 (OUT 아래)
    available.csv              마지막 조각에 통째로 든 클립 목록
    hazard_test/plan.csv       시험 영상 계획
    hazard_test/videos/        시험 영상(mp4) + 정답(json, parquet) + 미리보기(jpg)   → 드라이브 PBL2/hazard_test/videos
    yolo_eval/clips_selected.csv
    yolo_eval/images/          YOLO 평가용 클립 이미지(JPG)                          → 드라이브 PBL2/yolo_eval/images
디스크를 아끼려고 download.tar 는 풀지 않고 바로 읽고, 이미지는 JPG(품질 95)로 저장한다.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd

from . import spanzip
from .eval_detection import select_clips
from .make_testset import plan, render


def _size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6 if p.exists() else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="받은 이미지로 시험 영상·평가 이미지 만들기 (국내 컴퓨터용)")
    ap.add_argument("source", help="받으면서 꺼낸 이미지 폴더, 또는 download.tar / VS.zip / 조각 파일")
    ap.add_argument("cache", help="라벨 표 폴더 (objects.parquet, clips.csv)")
    ap.add_argument("out")
    ap.add_argument("--videos", type=int, default=2, help="카메라마다 종류별 시험 영상 수")
    ap.add_argument("--per-video", type=int, default=4, help="시험 영상 하나에 이어 붙일 클립 수")
    ap.add_argument("--n-eval", type=int, default=150, help="YOLO 평가용 클립 수 (0이면 건너뜀)")
    ap.add_argument("--jpg", type=int, default=95, help="JPG 품질")
    ap.add_argument("--keep-images", action="store_true", help="시험 영상 만든 뒤 클립 이미지를 지우지 않음")
    a = ap.parse_args()
    src, cache, out = Path(a.source), Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # source 가 '받으면서 꺼낸 이미지 폴더'(클립ID/이미지)면 그대로 쓰고, 아니면 tar/zip 에서 꺼냄
    folder_mode = src.is_dir() and any(d.is_dir() and any(f.suffix.lower() in (".jpg", ".png") for f in d.iterdir())
                                       for d in list(src.iterdir())[:20])
    print("[1/4] 클립 목록 읽기" + (" (이미지 폴더)" if folder_mode else " (압축 파일)"), flush=True)
    if folder_mode:
        from .aihub_stream import summarize_folder
        avail = summarize_folder(src, cache / "clips.csv")
        print(f"  클립 {len(avail)}개 중 완전한 클립 {int(avail.complete.sum())}개")
    else:
        avail = spanzip.summarize(src)
    avail.to_csv(out / "available.csv", index=False)

    def get_images(clip_ids: set[str], dst: Path) -> int:
        if not folder_mode:
            return spanzip.extract(src, dst, clip_ids, verbose=False, jpg_quality=a.jpg)
        n = 0
        for c in clip_ids:
            if (src / c).is_dir():
                shutil.copytree(src / c, dst / c, dirs_exist_ok=True)
                n += sum(1 for _ in (dst / c).iterdir())
        return n

    print("\n[2/4] 시험 영상 계획", flush=True)
    hz = out / "hazard_test"
    hz.mkdir(exist_ok=True)
    pl = plan(cache, out / "available.csv", a.per_video, a.videos)
    if pl.empty:
        print("  같은 자리에 이상주행 클립이 충분한 카메라가 없어 시험 영상을 만들 수 없음")
    else:
        pl.to_csv(hz / "plan.csv", index=False, encoding="utf-8-sig")
        v = pl.drop_duplicates("video_id")
        print(f"  영상 {len(v)}개, 종류별 {v.type.value_counts().sort_index().to_dict()}, 클립 {pl.clip_id.nunique()}개")

        print("\n[3/4] 클립 꺼내기 → 시험 영상 만들기", flush=True)
        if folder_mode:                          # 이미 꺼낸 폴더에서 바로 만듦 (복사 안 함)
            render(pl, src, cache, hz / "videos")
        else:
            n = get_images(set(pl.clip_id), hz / "images")
            print(f"  이미지 {n:,}장 꺼냄 ({_size_mb(hz / 'images'):.0f}MB)")
            render(pl, hz / "images", cache, hz / "videos")
            if not a.keep_images:
                shutil.rmtree(hz / "images", ignore_errors=True)
        print(f"  시험 영상 폴더 {_size_mb(hz / 'videos'):.0f}MB")

    if a.n_eval > 0:
        print(f"\n[4/4] YOLO 평가용 클립 {a.n_eval}개 고르기 → 꺼내기", flush=True)
        clips = pd.read_csv(cache / "clips.csv", dtype={"cctv_id": str})
        sel = select_clips(avail, clips, a.n_eval)
        ev = out / "yolo_eval"
        ev.mkdir(exist_ok=True)
        sel.to_csv(ev / "clips_selected.csv", index=False, encoding="utf-8-sig")
        for c in ["cctv_id", "day_night", "weather_group", "resolution"]:
            print(f"  {c}: {sel[c].value_counts().to_dict()}")
        n = get_images(set(sel.clip_id), ev / "images")
        print(f"  이미지 {n:,}장 꺼냄 ({_size_mb(ev / 'images'):.0f}MB)")

    print(f"\n끝 ({(time.time() - t0) / 60:.1f}분). 구글 드라이브에 올릴 것:")
    print(f"  {out / 'hazard_test' / 'videos'}  →  내 드라이브/PBL2/hazard_test/videos")
    if a.n_eval > 0:
        print(f"  {out / 'yolo_eval'}  →  내 드라이브/PBL2/yolo_eval  (clips_selected.csv 와 images 폴더)")
    print(f"  {cache / 'objects.parquet'}, {cache / 'clips.csv'}  →  내 드라이브/PBL2/cache_VL")


if __name__ == "__main__":
    main()
