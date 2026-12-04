"""도로장애물(AI Hub 178, 수도권 외) 데이터로 '국도 CCTV 처럼 작게 보이는' 장애물 학습 세트 만들기.

1) labels : 받은 라벨 묶음(anomaly.aihub_get 결과 *.tar)을 표 하나로 정리 → boxes.parquet
     python -m anomaly.obstacle_data labels LABEL_DIR OUT_DIR
   한 줄 = 상자 하나 (split, zip, image, w, h, cat, x, y, bw, bh)
2) images : 사진 묶음 하나를 받으면서 장애물(사람·동물 인형·봉투·표지판·라바콘·상자·돌) 있는 사진만 꺼내기
     python -m anomaly.obstacle_data images DATA_DIR --zip 3.Industrialroads_C01
   → DATA_DIR/images/사진이름.jpg (묶음 파일은 디스크에 안 쌓음, 끊기면 다시 실행하면 이어서)
3) build : YOLO 학습 세트 만들기 → DATA_DIR/yolo_cctv/ (+ yolo_cctv.zip, 코랩에 올릴 것)
     python -m anomaly.obstacle_data build DATA_DIR
   - 원래 사진 (640x360 으로 줄임): 원래 배운 것을 잊지 않게
   - '멀리서 본' 사진: 사진 2x2·3x3 장을 640x360 한 장에 이어 붙여, 장애물이 국도 CCTV 처럼 작게 보이게.
     원래 라바콘 높이 중간값 72px(1280 사진) → 모델 입력(640)에서 2x2 는 약 18px, 3x3 는 약 12px.
     국도 CCTV 실제 크기 라바콘은 경보 구역을 640 으로 넣으면 약 22px, 1280 이면 약 45px 이라 이 범위를 덮는다.
   - 같은 촬영(날짜_시각)의 사진은 학습·검증 중 한쪽에만 넣는다 (비슷한 장면이 양쪽에 섞이면 검증이 후해짐)
   - 클래스는 지금 장애물 모델과 같게: 0 dynamic_obstacle, 1 static_obstacle, 2 pothole, 3 normal_road
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import zipfile
from pathlib import Path

# AI Hub 178 의 장애물 종류 → 장애물 모델(배한원) 클래스 (OBSTACLE.md 표와 같게)
CATS = {1: "Animals(Dolls)", 2: "Person", 3: "Garbage bag & sacks", 4: "Construction signs & Parking prohibited board",
        5: "Traffic cone", 6: "Box", 7: "Stones on road", 8: "Pothole on road", 9: "Filled pothole", 10: "Manhole"}
TO_MODEL = {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 2, 9: 3, 10: 3}   # dynamic, static, pothole, normal_road


def read_label_tar(tar_path: Path):
    """aihub_get 으로 받은 tar(안에 zip 조각) → (zip 이름, json 이름, json dict) 차례로."""
    with tarfile.open(tar_path) as t:
        parts = sorted((m for m in t.getmembers() if m.isfile()), key=lambda m: m.name)
        data = b"".join(t.extractfile(m).read() for m in parts)
        zname = Path(parts[0].name.replace("\\", "/")).name.split(".zip")[0]
        split = "Validation" if "Validation" in parts[0].name else "Training"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            if n.endswith(".json"):
                yield split, zname, n, json.loads(z.read(n).decode("utf-8-sig"))


def labels(label_dir: Path, out_dir: Path) -> None:
    import pandas as pd
    rows, n_img = [], 0
    tars = sorted(label_dir.glob("*.tar"))
    for i, tp in enumerate(tars, 1):
        for split, zname, _, js in read_label_tar(tp):
            im = js["images"]
            n_img += 1
            anns = js.get("annotations") or []
            if not anns:
                rows.append(dict(split=split, zip=zname, image=im["file_name"], w=im["width"], h=im["height"],
                                 cat=0, x=0.0, y=0.0, bw=0.0, bh=0.0))
            for a in anns:
                x, y, bw, bh = a["bbox"]
                rows.append(dict(split=split, zip=zname, image=im["file_name"], w=im["width"], h=im["height"],
                                 cat=int(a["category_id"]), x=x, y=y, bw=bw, bh=bh))
        print(f"[{i}/{len(tars)}] {tp.name} → 지금까지 사진 {n_img:,}장", flush=True)
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "boxes.parquet", index=False)
    print(f"저장: {out_dir / 'boxes.parquet'} (사진 {n_img:,}장, 상자 {int((df.cat > 0).sum()):,}개)")


def images(data_dir: Path, zname: str, retries: int = 30, jpg: int = 90) -> None:
    import os
    import pandas as pd
    from .aihub_get import list_files
    from .aihub_stream import download
    d = pd.read_parquet(data_dir / "boxes.parquet", columns=["zip", "image", "cat"])
    want = {Path(n).stem for n in d[(d.zip == zname) & d.cat.between(1, 7)].image.unique()}
    files = [r for r in list_files(178) if "Images" in r["path"] and "TOA" in r["path"] and r["name"] == f"{zname}.zip"]
    if not files:
        raise SystemExit(f"사진 묶음 {zname}.zip 을 AI Hub 목록에서 못 찾음")
    f = files[0]
    print(f"{zname}.zip ({f['size']}, 파일번호 {f['filekey']}) 에서 장애물 사진 {len(want):,}장 꺼내기", flush=True)
    key = os.environ.get("AIHUB_KEY")
    if not key:
        import getpass
        key = getpass.getpass("AI Hub API 키 (입력해도 화면에 안 보임): ").strip()
    out = data_dir / "images"
    st = download(out, 178, f["filekey"], key, jpg, retries, names=want)
    have = sum(1 for p in out.glob("*.jpg") if p.stem in want)
    print(f"끝: 이 묶음 장애물 사진 {have:,}/{len(want):,}장 있음 → {out}  ({st})")


NAMES = ["dynamic_obstacle", "static_obstacle", "pothole", "normal_road"]
CANVAS = (640, 360)


def _yolo_lines(boxes, ox, oy, sx, sy, W, H, min_px=3.0) -> list[str]:
    """원래 사진 상자들 → 캔버스(W,H) 위 YOLO 줄. 너무 작아진 상자(min_px 미만)는 뺌."""
    out = []
    for cat, x, y, bw, bh in boxes:
        if cat not in TO_MODEL:
            continue
        x1, y1, w, h = ox + x * sx, oy + y * sy, bw * sx, bh * sy
        if min(w, h) < min_px:
            continue
        out.append(f"{TO_MODEL[cat]} {(x1 + w / 2) / W:.6f} {(y1 + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
    return out


def build(data_dir: Path, n_tiles: int = 4000, val_frac: float = 0.1, seed: int = 0) -> None:
    import random
    import shutil
    import cv2
    import numpy as np
    import pandas as pd
    rng = random.Random(seed)
    img_dir, out = data_dir / "images", data_dir / "yolo_cctv"
    have = {p.stem: p for p in img_dir.glob("*.jpg")}
    d = pd.read_parquet(data_dir / "boxes.parquet")
    d = d[d.image.map(lambda n: Path(n).stem in have)]
    boxes = {Path(k).stem: list(zip(g.cat, g.x, g.y, g.bw, g.bh)) for k, g in d.groupby("image")}
    sess = {k: "_".join(k.split("_")[3:5]) for k in boxes}           # 촬영 날짜_시각
    groups = sorted(set(sess.values()))
    rng.shuffle(groups)
    val_g = set(groups[:max(1, int(len(groups) * val_frac))])
    split = {k: ("val" if sess[k] in val_g else "train") for k in boxes}
    if out.exists():
        shutil.rmtree(out)
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
    W, H = CANVAS

    def save(sp, name, img, lines):
        cv2.imwrite(str(out / "images" / sp / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out / "labels" / sp / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")

    def load(k):
        return cv2.imread(str(have[k]))

    n = {"orig": 0, "tile": 0}
    for i, k in enumerate(sorted(boxes)):                             # 1) 원래 사진
        im = load(k)
        if im is None:
            continue
        h0, w0 = im.shape[:2]
        save(split[k], f"o_{k}", cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA),
             _yolo_lines(boxes[k], 0, 0, W / w0, H / h0, W, H))
        n["orig"] += 1
        if i % 1000 == 0:
            print(f"원래 사진 {i:,}/{len(boxes):,}", flush=True)
    for sp in ("train", "val"):                                      # 2) 멀리서 본 사진 (같은 쪽 사진끼리만 이어 붙임)
        keys = [k for k in boxes if split[k] == sp]
        m = n_tiles if sp == "train" else max(1, int(n_tiles * val_frac))
        for j in range(m):
            g = 2 if j % 2 == 0 else 3
            cw, ch = W // g, H // g
            canvas = np.zeros((H, W, 3), np.uint8)
            lines = []
            for r in range(g):
                for c in range(g):
                    k = rng.choice(keys)
                    im = load(k)
                    if im is None:
                        continue
                    h0, w0 = im.shape[:2]
                    canvas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = cv2.resize(im, (cw, ch), interpolation=cv2.INTER_AREA)
                    lines += _yolo_lines(boxes[k], c * cw, r * ch, cw / w0, ch / h0, W, H)
            save(sp, f"t{g}_{j:05d}", canvas, lines)
            n["tile"] += 1
            if j % 1000 == 0:
                print(f"멀리서 본 사진 ({sp}) {j:,}/{m:,}", flush=True)
    (out / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n"
                                   + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(NAMES)), encoding="utf-8")
    cnt = {sp: sum(1 for _ in (out / "images" / sp).iterdir()) for sp in ("train", "val")}
    print(f"학습 세트: 원래 {n['orig']:,}장 + 멀리서 본 {n['tile']:,}장 → 학습 {cnt['train']:,} / 검증 {cnt['val']:,}")
    zp = shutil.make_archive(str(data_dir / "yolo_cctv"), "zip", out)
    print(f"코랩에 올릴 파일: {zp} ({Path(zp).stat().st_size / 1e9:.2f}GB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="도로장애물 학습 세트 만들기")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("labels", help="라벨 tar 들을 표로 정리")
    p.add_argument("label_dir"); p.add_argument("out_dir")
    p = sub.add_parser("images", help="사진 묶음 하나를 받으면서 장애물 사진만 꺼내기")
    p.add_argument("data_dir"); p.add_argument("--zip", required=True, help="예: 3.Industrialroads_C01")
    p = sub.add_parser("build", help="YOLO 학습 세트 만들기 (원래 사진 + 멀리서 본 사진)")
    p.add_argument("data_dir"); p.add_argument("--tiles", type=int, default=4000, help="멀리서 본 사진 수 (학습용)")
    a = ap.parse_args()
    if a.cmd == "labels":
        labels(Path(a.label_dir), Path(a.out_dir))
    elif a.cmd == "images":
        images(Path(a.data_dir), a.zip)
    elif a.cmd == "build":
        build(Path(a.data_dir), a.tiles)


if __name__ == "__main__":
    main()
