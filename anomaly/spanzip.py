"""분할 압축(VS.z01, VS.z02, VS.zip)의 '마지막 조각(VS.zip)'만으로 그 안에 든 파일을 꺼내는 도구.

AI Hub 원천데이터는 수백 GB 분할 압축이라 전체를 받기 어렵다.
분할 압축은 마지막 조각 끝에 '전체 파일 목록(중앙 디렉터리)'이 있고, 각 파일이 몇 번째 조각에
들어 있는지 적혀 있다. 그래서 마지막 조각 하나만 받아도, 그 조각 안에 통째로 들어 있는 파일은 꺼낼 수 있다.
(파이썬 zipfile 은 분할 압축을 열지 못해서 목록을 직접 읽는다. ZIP64 지원)

    python -m anomaly.spanzip list VS.zip                 # 마지막 조각에 든 파일 수·클립 수 요약
    python -m anomaly.spanzip extract VS.zip OUT --clips clips.txt   # 고른 클립의 이미지만 꺼내기

VS.zip 자리에 다음도 넣을 수 있다 (디스크를 아끼려고 풀거나 합치지 않고 바로 읽음):
    download.tar          aihub 다운로드 결과 (안에 VS.zip.part0, part1 ... 이 든 tar)
    VS.zip.part0          조각 파일 중 하나 (같은 폴더의 조각을 번호순으로 이어 읽음)
    폴더                   그 안의 *.zip.part* 또는 *.zip
"""

from __future__ import annotations

import argparse
import re
import struct
import tarfile
import zlib
from dataclasses import dataclass
from pathlib import Path

EOCD_SIG = b"PK\x05\x06"
Z64_LOC_SIG = b"PK\x06\x07"
Z64_EOCD_SIG = b"PK\x06\x06"
CDH_SIG = b"PK\x01\x02"
LFH_SIG = b"PK\x03\x04"


@dataclass
class Entry:
    name: str
    method: int
    comp_size: int
    size: int
    disk: int          # 이 파일 데이터가 시작하는 조각 번호 (0부터)
    offset: int        # 그 조각 안에서의 위치
    crc: int


class Source:
    """여러 조각(파일 일부 구간)을 이어 붙인 것처럼 읽는 가상 파일."""

    def __init__(self, segments: list[tuple[Path, int, int]]):
        self.segments = segments                      # (파일, 시작 위치, 길이)
        self.starts, t = [], 0
        for _, _, n in segments:
            self.starts.append(t)
            t += n
        self.size, self.pos, self._fh = t, 0, {}

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = pos if whence == 0 else (self.pos + pos if whence == 1 else self.size + pos)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        out = []
        while n > 0 and self.pos < self.size:
            k = max(i for i, s in enumerate(self.starts) if s <= self.pos)
            path, off, length = self.segments[k]
            inner = self.pos - self.starts[k]
            take = min(n, length - inner)
            fh = self._fh.get(path) or self._fh.setdefault(path, open(path, "rb"))
            fh.seek(off + inner)
            chunk = fh.read(take)
            if not chunk:
                break
            out.append(chunk)
            self.pos += len(chunk)
            n -= len(chunk)
        return b"".join(out)

    def close(self) -> None:
        for fh in self._fh.values():
            fh.close()
        self._fh = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


_PART = re.compile(r"\.part(\d+)$")


def _part_no(name: str) -> int:
    m = _PART.search(name)
    return int(m.group(1)) if m else -1


def open_source(path: str | Path) -> Source:
    """zip / 조각 파일 / 폴더 / aihub download.tar 를 하나의 마지막 조각(VS.zip)처럼 연다."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".tar":
        with tarfile.open(p, "r:", errors="surrogateescape") as tf:
            mem = [m for m in tf.getmembers() if m.isfile() and re.search(r"\.zip(\.part\d+)?$", m.name, re.I)]
        if not mem:
            raise ValueError(f"tar 안에 .zip 또는 .zip.part 파일이 없음: {p}")
        mem.sort(key=lambda m: _part_no(m.name))
        return Source([(p, m.offset_data, m.size) for m in mem])
    if p.is_dir():
        parts = sorted((q for q in p.rglob("*") if q.is_file() and re.search(r"\.zip\.part\d+$", q.name, re.I)),
                       key=lambda q: _part_no(q.name))
        if not parts:
            parts = [q for q in p.rglob("*.zip")][:1]
        if not parts:
            raise ValueError(f"폴더 안에 .zip 또는 .zip.part 파일이 없음: {p}")
        return Source([(q, 0, q.stat().st_size) for q in parts])
    if _PART.search(p.name):
        base = _PART.sub("", p.name)
        parts = sorted((q for q in p.parent.iterdir() if q.name.startswith(base + ".part") and _PART.search(q.name)),
                       key=lambda q: _part_no(q.name))
        return Source([(q, 0, q.stat().st_size) for q in parts])
    return Source([(p, 0, p.stat().st_size)])


def _decode(raw: bytes, flags: int) -> str:
    if flags & 0x800:
        return raw.decode("utf-8", "replace")
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("cp437")


def read_directory(path: str | Path) -> tuple[list[Entry], int]:
    """마지막 조각에서 전체 파일 목록을 읽는다. 반환: (항목 목록, 마지막 조각 번호)"""
    with open_source(path) as f:
        size = f.size
        tail_len = min(size, 65536 + 22 + 20)
        f.seek(size - tail_len)
        tail = f.read(tail_len)
        i = tail.rfind(EOCD_SIG)
        if i < 0:
            raise ValueError("압축 끝 정보(EOCD)를 찾을 수 없음: 마지막 조각(.zip)이 맞는지 확인")
        (disk_no, cd_disk, n_this, n_total, cd_size, cd_off, _) = struct.unpack("<HHHHIIH", tail[i + 4:i + 22])
        # ZIP64: 값이 꽉 차 있으면 ZIP64 레코드에 진짜 값이 있다
        j = tail.rfind(Z64_LOC_SIG, 0, i)
        if j >= 0:
            z64_disk, z64_off, total_disks = struct.unpack("<IQI", tail[j + 4:j + 20])
            if z64_disk != total_disks - 1:
                raise ValueError("ZIP64 끝 정보가 다른 조각에 있음: 이 도구로는 처리 불가")
            f.seek(z64_off)
            rec = f.read(56)
            if rec[:4] != Z64_EOCD_SIG:
                raise ValueError("ZIP64 끝 정보가 손상됨")
            (_, _, _, disk_no, cd_disk, n_this, n_total, cd_size, cd_off) = struct.unpack("<QHHIIQQQQ", rec[4:56])
        if cd_disk != disk_no:
            raise ValueError(f"파일 목록이 {cd_disk + 1}번째 조각에서 시작함: 그 조각도 받아야 함")
        f.seek(cd_off)
        cd = f.read(cd_size)

    entries, p = [], 0
    for _ in range(n_total):
        if cd[p:p + 4] != CDH_SIG:
            raise ValueError(f"파일 목록 손상 (위치 {p})")
        # 중앙 디렉터리 항목: 버전2·버전2·플래그·방식·시각·날짜 / CRC·압축크기·원래크기 /
        #                    이름길이·추가길이·주석길이·시작조각·내부속성 / 외부속성·위치
        (_, _, flags, method, _, _, crc, csize, usize, nlen, elen, clen, dstart, _, _, off) = struct.unpack(
            "<6H3I5HII", cd[p + 4:p + 46])
        name = _decode(cd[p + 46:p + 46 + nlen], flags)
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        # ZIP64 추가 정보: 꽉 찬 값만 순서대로 들어 있다
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:
                vals, r = extra[q + 4:q + 4 + hlen], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                if dstart == 0xFFFF:
                    dstart = struct.unpack("<I", vals[r:r + 4])[0]
            q += 4 + hlen
        entries.append(Entry(name, method, csize, usize, dstart, off, crc))
        p += 46 + nlen + elen + clen
    return entries, disk_no


def _read_entry(f, e: Entry, last_disk_size: int) -> bytes | None:
    """마지막 조각 안에 통째로 든 항목만 읽는다. 다음 조각으로 넘어가면 None."""
    f.seek(e.offset)
    h = f.read(30)
    if h[:4] != LFH_SIG:
        return None
    nlen, elen = struct.unpack("<HH", h[26:30])
    start = e.offset + 30 + nlen + elen
    if start + e.comp_size > last_disk_size:
        return None
    f.seek(start)
    data = f.read(e.comp_size)
    if e.method == 0:
        out = data
    elif e.method == 8:
        out = zlib.decompress(data, -15)
    else:
        raise ValueError(f"지원하지 않는 압축 방식 {e.method}: {e.name}")
    if zlib.crc32(out) & 0xFFFFFFFF != e.crc:
        raise ValueError(f"CRC 불일치: {e.name}")
    return out


_IMG = re.compile(r"\.(png|jpg|jpeg)$", re.I)
_CLIP = re.compile(r"([^/\\]+)_(\d+)\.(?:png|jpg|jpeg)$", re.I)


def available_images(entries: list[Entry], last_disk: int):
    """마지막 조각에서 시작하는 이미지 항목 → (클립ID, 프레임번호, 항목) 목록"""
    out = []
    for e in entries:
        if e.disk != last_disk or not _IMG.search(e.name):
            continue
        m = _CLIP.search(e.name)
        if m:
            out.append((m.group(1), int(m.group(2)), e))
    return out


def extract(path: str | Path, out_dir: str | Path, clip_ids: set[str] | None = None,
            verbose: bool = True, jpg_quality: int | None = None) -> int:
    """고른 클립의 이미지를 OUT/클립ID/파일명 으로 꺼낸다. 반환: 꺼낸 파일 수
    jpg_quality 를 주면 JPG 로 바꿔 저장 (95면 눈으로 구분 어려운 고화질, 용량은 PNG의 약 1/5~1/10)"""
    entries, last = read_directory(path)
    imgs = available_images(entries, last)
    if clip_ids is not None:
        imgs = [x for x in imgs if x[0] in clip_ids]
    imgs.sort(key=lambda x: x[2].offset)          # 파일 앞에서부터 순서대로 읽어 빠르게
    out_dir = Path(out_dir)
    if jpg_quality:
        import cv2
        import numpy as np
    n = 0
    with open_source(path) as f:
        size = f.size
        for k, (clip, _, e) in enumerate(imgs):
            data = _read_entry(f, e, size)
            if data is None:
                continue
            dst = out_dir / clip / Path(e.name.replace("\\", "/")).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if jpg_quality and dst.suffix.lower() != ".jpg":
                im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)]) if im is not None else (False, None)
                if not ok:
                    raise ValueError(f"이미지를 읽을 수 없음: {e.name}")
                dst = dst.with_suffix(".jpg")
                data = buf.tobytes()
            dst.write_bytes(data)
            n += 1
            if verbose and (k + 1) % 2000 == 0:
                print(f"  {k + 1}/{len(imgs)}")
    return n


def summarize(path: str | Path):
    """마지막 조각에 든 클립별 프레임 수 표 (pandas DataFrame)."""
    import pandas as pd
    entries, last = read_directory(path)
    imgs = available_images(entries, last)
    all_imgs = [(m.group(1), int(m.group(2))) for e in entries if (m := _CLIP.search(e.name))]
    total = pd.DataFrame(all_imgs, columns=["clip_id", "frame"]).groupby("clip_id").size().rename("total_frames")
    have = pd.DataFrame([(c, f) for c, f, _ in imgs], columns=["clip_id", "frame"]).groupby("clip_id").size()
    df = pd.concat([total, have.rename("frames_in_last")], axis=1).fillna(0).astype(int)
    df["complete"] = df.frames_in_last == df.total_frames
    print(f"전체 항목 {len(entries):,}개, 조각 {last + 1}개 중 마지막 조각에 이미지 {len(imgs):,}장")
    print(f"마지막 조각에 통째로 든 클립 {int(df.complete.sum())}개 (일부만 든 클립 {int(((df.frames_in_last > 0) & ~df.complete).sum())}개)")
    return df[df.frames_in_last > 0].reset_index().rename(columns={"index": "clip_id"})


def main() -> None:
    ap = argparse.ArgumentParser(description="분할 압축 마지막 조각에서 이미지 꺼내기")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list"); s.add_argument("zip"); s.add_argument("--save", help="클립 목록 csv 저장")
    x = sub.add_parser("extract"); x.add_argument("zip"); x.add_argument("out")
    x.add_argument("--clips", help="꺼낼 클립ID 목록 파일 (한 줄에 하나, 또는 clip_id 열이 있는 csv)")
    x.add_argument("--jpg", type=int, default=None, metavar="품질", help="JPG로 바꿔 저장 (예: 95)")
    a = ap.parse_args()
    if a.cmd == "list":
        df = summarize(a.zip)
        if a.save:
            df.to_csv(a.save, index=False)
            print("저장:", a.save)
    else:
        clips = None
        if a.clips:
            text = Path(a.clips).read_text(encoding="utf-8-sig").splitlines()
            head = [h.strip() for h in text[0].split(",")] if text else []
            col = head.index("clip_id") if "clip_id" in head else 0      # csv면 clip_id 열, 아니면 첫 열
            rows = text[1:] if "clip_id" in head else text
            clips = {t.split(",")[col].strip() for t in rows if t.strip()}
        n = extract(a.zip, a.out, clips, jpg_quality=a.jpg)
        print(f"꺼낸 이미지 {n:,}장 → {a.out}")


if __name__ == "__main__":
    main()
