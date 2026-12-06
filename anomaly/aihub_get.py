"""AI Hub 데이터셋에서 이름에 특정 글자가 든 파일만 골라 받기 (작은 라벨 파일용).

    # 도로장애물(수도권 외, 178) 장애물(TOA) 라벨만 모두 받기 → OUT/파일번호.tar
    python -m anomaly.aihub_get 178 OUT --match Annotations --match TOA
    # 목록만 보기
    python -m anomaly.aihub_get 178 OUT --match Annotations --match TOA --list

API 키는 화면에 안 보이게 입력받는다 (또는 환경변수 AIHUB_KEY). 이미 받은 파일은 건너뛴다.
큰 사진 묶음은 anomaly.obstacle_data images 로 '받으면서 필요한 사진만 꺼내기'를 쓴다.
"""

from __future__ import annotations

import argparse
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

INFO_URL = "https://api.aihub.or.kr/info/{dataset}.do"
DOWN_URL = "https://api.aihub.or.kr/down/0.6/{dataset}.do?fileSn={filekey}"


def list_files(dataset: int) -> list[dict]:
    """AI Hub 파일 목록(트리 글자)을 [{path, name, size, filekey}] 로."""
    req = urllib.request.Request(INFO_URL.format(dataset=dataset), headers={"User-Agent": "curl/8.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            text = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:                         # AI Hub 는 목록을 주면서도 502 를 붙여 보냄
        text = e.read().decode("utf-8", "replace")
    stack, rows = [], []
    for line in text.split("\n"):
        m = re.match(r"^([\s│├└─]*?)[├└]─(.*)$", line)
        if not m:
            continue
        depth = len(m.group(1)) // 4
        name = m.group(2).strip()
        stack = stack[:depth] + [name]
        f = re.match(r"(.+?) \| (.+?) \| (\d+)$", name)
        if f:
            rows.append(dict(path="/".join(stack[:-1]), name=f.group(1), size=f.group(2), filekey=int(f.group(3))))
    return rows


def size_mb(s: str) -> float:
    v, u = s.split()
    return float(v) * {"B": 1 / 1048576, "KB": 1 / 1024, "MB": 1, "GB": 1024, "TB": 1048576}[u]


def fetch(dataset: int, filekey: int, key: str, dst: Path, retries: int = 5) -> bool:
    tmp = dst.with_suffix(".part")
    for attempt in range(retries + 1):
        if attempt:
            print(f"    다시 받기 {attempt}", flush=True)
            time.sleep(10)
        req = urllib.request.Request(DOWN_URL.format(dataset=dataset, filekey=filekey),
                                     headers={"apikey": key, "User-Agent": "aihub-get-client"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
                ctype = r.headers.get("Content-Type", "")
                if "json" in ctype or "text" in ctype:
                    print("    서버 응답:", r.read(2000).decode("utf-8", "replace"))
                    fh.close(); tmp.unlink(missing_ok=True)
                    return False
                while c := r.read(1 << 20):
                    fh.write(c)
            os.replace(tmp, dst)
            return True
        except urllib.error.HTTPError as e:
            print(f"    실패 (HTTP {e.code}):", e.read(2000).decode("utf-8", "replace"))
            return False
        except Exception as e:
            print(f"    오류: {type(e).__name__}: {e}", flush=True)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="AI Hub 에서 이름에 글자가 든 파일만 받기")
    ap.add_argument("dataset", type=int)
    ap.add_argument("out")
    ap.add_argument("--match", action="append", default=[], help="경로+이름에 이 글자가 모두 들어간 파일만 (여러 번 가능)")
    ap.add_argument("--list", action="store_true", help="받지 않고 목록만")
    a = ap.parse_args()
    rows = [r for r in list_files(a.dataset) if all(m in f"{r['path']}/{r['name']}" for m in a.match)]
    print(f"고른 파일 {len(rows)}개, 합계 {sum(size_mb(r['size']) for r in rows):,.0f}MB")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "files.csv", "w", encoding="utf-8-sig") as fh:
        fh.write("filekey,path,name,size\n")
        for r in rows:
            fh.write(f"{r['filekey']},{r['path']},{r['name']},{r['size']}\n")
    if a.list:
        for r in rows:
            print(f"  {r['filekey']}  {r['path']}/{r['name']}  {r['size']}")
        return
    key = os.environ.get("AIHUB_KEY")
    if not key:
        import getpass
        key = getpass.getpass("AI Hub API 키 (입력해도 화면에 안 보임): ").strip()
    ok = 0
    for i, r in enumerate(rows, 1):
        dst = out / f"{r['filekey']}.tar"
        if dst.exists():
            ok += 1
            continue
        print(f"[{i}/{len(rows)}] {r['path'].split('/')[-1]}/{r['name']} ({r['size']})", flush=True)
        ok += fetch(a.dataset, r["filekey"], key, dst)
    print(f"끝: {ok}/{len(rows)}개 받음 → {out}")


if __name__ == "__main__":
    main()
