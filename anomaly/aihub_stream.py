"""AI Hub 원천 이미지를 '받으면서 바로' 꺼내기 (tar·zip 을 디스크에 쌓지 않음).

AI Hub 다운로드는 tar 로 오고(안에 VS.zip.part0, part1073741824, ... 조각), 이어받기를 지원하지 않는다.
zip 안의 파일은 앞에서부터 '이름·크기 + 내용' 순서로 들어 있으므로, 받는 대로 한 장씩 풀어
JPG 로 저장하면 된다. 끊기면 처음부터 다시 받지만, 이미 저장한 이미지는 건너뛴다.
받다 만 tar 파일에서도 그때까지 든 이미지를 꺼낼 수 있다.

    # 받으면서 꺼내기 (API 키는 화면에 안 보이게 입력받음)
    python -m anomaly.aihub_stream download OUT --filekey 551700
    # 이미 받은(받다 만) tar 에서 꺼내기
    python -m anomaly.aihub_stream file download.tar OUT

OUT/클립ID/클립ID_0001.jpg 로 저장. JPG 품질 기본 95.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import sys
import time
import zlib
from pathlib import Path

LFH_SIG = b"PK\x03\x04"
CDH_SIG = b"PK\x01\x02"
EOCD_SIG = b"PK\x05\x06"
DOWN_URL = "https://api.aihub.or.kr/down/0.6/{dataset}.do?fileSn={filekey}"
_IMG = re.compile(r"([^/\\]+)_(\d+)\.(png|jpg|jpeg)$", re.I)


class TarZipStream:
    """tar 스트림 안의 zip 조각들(.zip, .zip.partN)을 이어 붙인 한 줄 바이트로 읽는다 (앞으로만)."""

    def __init__(self, raw):
        self.raw, self.remain, self.done, self.members, self._pad = raw, 0, False, [], 0

    def _read_exact(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            c = self.raw.read(min(n - len(out), 1 << 20))
            if not c:
                break
            out += c
        return bytes(out)

    def _skip(self, n: int) -> None:
        while n > 0:
            c = self.raw.read(min(n, 1 << 20))
            if not c:
                self.done = True
                return
            n -= len(c)

    def _next_member(self) -> bool:
        longname = None
        while True:
            h = self._read_exact(512)
            if len(h) < 512 or h == b"\0" * 512:
                self.done = True
                return False
            typ = h[156:157]
            if h[124] & 0x80:                                   # 아주 큰 크기는 base-256
                size = int.from_bytes(h[125:136], "big")
            else:
                size = int(h[124:136].rstrip(b"\0 ") or b"0", 8)
            pad = (-size) % 512
            if typ in (b"L", b"x", b"g"):                        # 긴 이름 / 확장 헤더
                data = self._read_exact(size)
                self._skip(pad)
                if typ == b"L":
                    longname = data.rstrip(b"\0").decode("utf-8", "replace")
                elif typ == b"x":
                    m = re.search(rb"\d+ path=([^\n]*)\n", data)
                    if m:
                        longname = m.group(1).decode("utf-8", "replace")
                continue
            name = longname or h[:100].rstrip(b"\0").decode("utf-8", "replace")
            longname = None
            # 묶음 조각 이름: X.zip, X.zip.part123, 나눠 압축한 X.z01, X.z01.part123
            if typ in (b"0", b"\0") and re.search(r"\.(zip|z\d+)(\.part\d+)?$", name, re.I):
                self.remain, self._pad = size, pad
                self.members.append(name)
                if len(self.members) == 1:
                    print(f"  묶음 조각 찾음: {name}", flush=True)
                return True
            print(f"  (zip 조각이 아니라 건너뜀: {name}, {size / 1e9:.2f}GB)", flush=True)
            self._skip(size + pad)

    def read(self, n: int) -> bytes:
        out = []
        while n > 0 and not self.done:
            if self.remain == 0:
                if self.members:
                    self._skip(self._pad)
                    self._pad = 0
                if not self._next_member():
                    break
            c = self.raw.read(min(n, self.remain, 1 << 22))
            if not c:
                self.done = True
                break
            self.remain -= len(c)
            n -= len(c)
            out.append(c)
        return b"".join(out)


def iter_zip_entries(s, stats: dict):
    """zip 바이트 줄에서 (이름, 원래 데이터)를 차례로 꺼낸다. 첫 파일은 앞 조각에서 이어진 것이라 건너뜀."""
    buf, eof = bytearray(), False

    def need(k: int) -> bool:
        nonlocal eof
        while len(buf) < k and not eof:
            c = s.read(max(k - len(buf), 1 << 22))
            if not c:
                eof = True
            buf.extend(c)
        return len(buf) >= k

    def resync(start: int) -> bool:
        while True:
            i = buf.find(LFH_SIG, start)
            if i >= 0:
                del buf[:i]
                return True
            keep = buf[-3:]
            buf.clear(); buf.extend(keep)
            start = 0
            if not need(len(buf) + (1 << 22)) and buf.find(LFH_SIG) < 0:
                return False

    if not resync(0):
        return
    while need(30):
        sig = bytes(buf[:4])
        if sig in (CDH_SIG, EOCD_SIG):
            stats["reached_end"] = True
            return
        if sig != LFH_SIG:
            stats["resync"] += 1
            if not resync(1):
                return
            continue
        flag, method, _, _, crc, csize, usize, nlen, elen = struct.unpack("<HHHHIIIHH", buf[6:30])
        if method not in (0, 8) or nlen == 0 or nlen > 1024 or (csize > 512 << 20 and csize != 0xFFFFFFFF):
            stats["resync"] += 1                                 # 압축 데이터 속 우연한 'PK' → 다음 파일 찾기
            if not resync(1):
                return
            continue
        if not need(30 + nlen + elen):
            return
        name = bytes(buf[30:30 + nlen]).decode("utf-8" if flag & 0x800 else "cp949", "replace")
        extra = bytes(buf[30 + nlen:30 + nlen + elen])
        if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF:          # ZIP64 크기
            q = 0
            while q + 4 <= len(extra):
                hid, hl = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:
                    v, r = extra[q + 4:q + 4 + hl], 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", v[r:r + 8])[0]; r += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", v[r:r + 8])[0]
                q += 4 + hl
        if flag & 0x8 and method == 8:                          # 크기가 뒤에 적힌 방식: 압축이 끝날 때까지 풀어 보며 읽음
            del buf[:30 + nlen + elen]
            d, parts, pos = zlib.decompressobj(-15), [], 0
            try:
                while not d.eof:
                    if pos >= len(buf) and not need(len(buf) + 1):
                        stats["truncated"] = name
                        return
                    chunk = bytes(buf[pos:])
                    pos = len(buf)
                    parts.append(d.decompress(chunk))
            except zlib.error:
                stats["resync"] += 1
                if not resync(0):
                    return
                continue
            del buf[:pos - len(d.unused_data)]
            need(28)
            off = 4 if bytes(buf[:4]) == b"PK\x07\x08" else 0      # 뒤에 적힌 crc·크기 (서명은 있을 수도 없을 수도)
            crc = struct.unpack("<I", buf[off:off + 4])[0]
            nxt = off + 12
            for L in (8, 16):                                     # 크기 칸이 4바이트씩(8) 또는 ZIP64 8바이트씩(16)
                if bytes(buf[off + 4 + L:off + 8 + L]) in (LFH_SIG, CDH_SIG, EOCD_SIG):
                    nxt = off + 4 + L
                    break
            del buf[:nxt]
            yield name, 0, crc, b"".join(parts)                  # 이미 푼 데이터
            continue
        if flag & 0x8:                                          # 크기가 뒤에 적힌 방식 + 압축 안 함: 못 읽음
            stats["unsupported"] += 1
            if not resync(4):
                return
            continue
        start = 30 + nlen + elen
        if not need(start + csize):
            stats["truncated"] = name
            return
        data = bytes(buf[start:start + csize])
        del buf[:start + csize]
        yield name, method, crc, data


class _Limit:
    """max_bytes 만큼 읽으면 끝난 것처럼 빈 바이트를 돌려준다 (큰 묶음의 앞부분만 받기)."""

    def __init__(self, raw, max_bytes: int, stats: dict):
        self.raw, self.left, self.stats = raw, max_bytes, stats

    def read(self, k: int) -> bytes:
        if self.left <= 0:
            self.stats["stopped_at_limit"] = True
            return b""
        c = self.raw.read(min(k, self.left))
        self.left -= len(c)
        return c


class _Progress:
    def __init__(self, raw, every_mb: int = 256):
        self.raw, self.n, self.t0, self.every, self.next = raw, 0, time.time(), every_mb << 20, every_mb << 20
        self.stats = None

    def read(self, k: int) -> bytes:
        c = self.raw.read(k)
        self.n += len(c)
        if self.n >= self.next:
            self.next += self.every
            dt = max(time.time() - self.t0, 1e-6)
            st = self.stats or {}
            print(f"  받음 {self.n / 1e9:.2f}GB ({self.n / dt / 1e6:.1f}MB/s) | 저장 {st.get('written', 0):,}장"
                  f" 건너뜀 {st.get('existing', 0):,}장 | 다른 클립·파일 {st.get('other', 0):,}"
                  f" 못읽음 {st.get('unsupported', 0):,} 다시찾기 {st.get('resync', 0):,}"
                  f" | 최근 파일 {st.get('last_name', '-')}", flush=True)
        return c


def extract_stream(raw, out_dir: Path, jpg_quality: int | None = 95, clip_ids: set[str] | None = None,
                   verbose: bool = True, names: set[str] | None = None, max_bytes: int | None = None) -> dict:
    """tar 스트림(또는 파일)에서 이미지를 꺼내 OUT/클립ID/ 에 저장. 이미 있는 파일은 건너뜀.
    names 를 주면 파일 이름(확장자 뺀 것)이 그 안에 있는 것만 OUT/ 바로 아래에 저장 (클립 폴더 없이)."""
    import cv2
    import numpy as np
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = dict(written=0, existing=0, other=0, crc_error=0, resync=0, unsupported=0, truncated=None, reached_end=False,
                 stopped_at_limit=False)
    if max_bytes:
        raw = _Limit(raw, max_bytes, stats)
    if verbose:
        raw = _Progress(raw)
        raw.stats = stats
    for name, method, crc, data in iter_zip_entries(TarZipStream(raw), stats):
        stats["last_name"] = name[-60:]
        m = _IMG.search(name.replace("\\", "/"))
        fname = Path(name.replace("\\", "/")).name
        if not m or (clip_ids is not None and m.group(1) not in clip_ids)                 or (names is not None and Path(fname).stem not in names):
            stats["other"] += 1
            continue
        sub = out_dir if names is not None else out_dir / m.group(1)
        dst = sub / (Path(fname).stem + ".jpg" if jpg_quality else fname)
        if dst.exists():
            stats["existing"] += 1
            continue
        raw_img = zlib.decompress(data, -15) if method == 8 else data
        if zlib.crc32(raw_img) & 0xFFFFFFFF != crc:
            stats["crc_error"] += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if jpg_quality:
            im = cv2.imdecode(np.frombuffer(raw_img, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                stats["crc_error"] += 1
                continue
            raw_img = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)])[1].tobytes()
        tmp = dst.with_suffix(dst.suffix + ".tmp")                  # 쓰다 끊겨도 깨진 파일이 남지 않게
        tmp.write_bytes(raw_img)
        os.replace(tmp, dst)
        stats["written"] += 1
    return stats


def download(out_dir: Path, dataset: int, filekey: int, key: str, jpg_quality: int | None, retries: int,
             clip_ids: set[str] | None = None, names: set[str] | None = None, max_bytes: int | None = None) -> dict:
    """받으면서 꺼내기. 끊기면 처음부터 다시 받되(서버가 이어받기 미지원) 이미 저장한 이미지는 건너뜀."""
    import urllib.error
    import urllib.request
    url = DOWN_URL.format(dataset=dataset, filekey=filekey)
    total = None
    for attempt in range(retries + 1):
        if attempt:
            print(f"\n연결이 끊김 → {attempt}번째 다시 받기 (이미 저장한 이미지는 건너뜀)", flush=True)
            time.sleep(15)
        req = urllib.request.Request(url, headers={"apikey": key, "User-Agent": "aihub-stream-client"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                ctype = r.headers.get("Content-Type", "")
                if "json" in ctype or "text" in ctype:
                    print("서버 응답:", r.read(2000).decode("utf-8", "replace"))
                    return {}
                st = extract_stream(r, out_dir, jpg_quality, clip_ids, names=names, max_bytes=max_bytes)
        except urllib.error.HTTPError as e:
            print(f"다운로드 실패 (HTTP {e.code}):", e.read(2000).decode("utf-8", "replace"))
            return {}
        except Exception as e:                      # 연결 끊김 등
            print(f"  오류: {type(e).__name__}: {e}", flush=True)
            continue
        total = st
        print(f"  이번 시도: 저장 {st['written']:,}장, 건너뜀 {st['existing']:,}장, 끝까지 받음 {st['reached_end']}")
        if st["reached_end"] or st.get("stopped_at_limit"):
            break
    return total or {}


def summarize_folder(out_dir: Path, clips_csv: Path | None = None):
    """꺼낸 폴더의 클립별 이미지 수 → available 표 (clip_id, frames_in_last, total_frames, complete)."""
    import pandas as pd
    rows = [(d.name, sum(1 for f in d.iterdir() if _IMG.search(f.name))) for d in out_dir.iterdir() if d.is_dir()]
    df = pd.DataFrame(rows, columns=["clip_id", "frames_in_last"])
    if clips_csv is not None and Path(clips_csv).exists():
        c = pd.read_csv(clips_csv, usecols=["clip_id", "n_frames"])
        df = df.merge(c.rename(columns={"n_frames": "total_frames"}), on="clip_id", how="left")
        df["complete"] = df.frames_in_last >= df.total_frames.fillna(10**9)
    else:
        df["total_frames"], df["complete"] = None, False
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="AI Hub 원천 이미지를 받으면서 바로 꺼내기")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="AI Hub 에서 받으면서 꺼내기 (국내에서만 가능)")
    d.add_argument("out"); d.add_argument("--dataset", type=int, default=71566); d.add_argument("--filekey", type=int, default=551700)
    d.add_argument("--retries", type=int, default=30, help="끊겼을 때 다시 받을 횟수")
    f = sub.add_parser("file", help="이미 받은(받다 만) tar 에서 꺼내기")
    f.add_argument("tar"); f.add_argument("out")
    d.add_argument("--max-gb", type=float, default=None, help="이만큼(GB) 받으면 멈춤 (큰 묶음의 앞부분만)")
    for p in (d, f):
        p.add_argument("--clips", default=None, help="이 클립들만 꺼냄 (클립ID 한 줄에 하나인 txt)")
        p.add_argument("--jpg", type=int, default=95, help="JPG 품질 (0이면 원본 PNG 그대로)")
        p.add_argument("--clips-csv", default=None, help="clips.csv 경로 (완전한 클립 수 세기용)")
    a = ap.parse_args()
    out = Path(a.out)
    jpg = a.jpg or None
    clip_ids = None
    if a.clips:
        clip_ids = {l.strip() for l in Path(a.clips).read_text(encoding="utf-8").splitlines() if l.strip()}
        print(f"꺼낼 클립 후보 {len(clip_ids):,}개")
    t0 = time.time()
    if a.cmd == "download":
        key = os.environ.get("AIHUB_KEY")
        if not key:
            import getpass
            key = getpass.getpass("AI Hub API 키 (입력해도 화면에 안 보임): ").strip()
        st = download(out, a.dataset, a.filekey, key, jpg, a.retries, clip_ids,
                      max_bytes=int(a.max_gb * 1e9) if a.max_gb else None)
    else:
        with open(a.tar, "rb") as fh:
            st = extract_stream(fh, out, jpg, clip_ids)
    print(f"\n끝 ({(time.time() - t0) / 60:.1f}분): {st}")
    if out.exists():
        df = summarize_folder(out, a.clips_csv)
        print(f"클립 폴더 {len(df)}개, 이미지 {int(df.frames_in_last.sum()):,}장"
              + (f", 완전한 클립 {int(df.complete.sum())}개" if a.clips_csv else ""))
        df.to_csv(out.parent / f"{out.name}_available.csv", index=False)
        print("목록 저장:", out.parent / f"{out.name}_available.csv")


if __name__ == "__main__":
    sys.exit(main())
