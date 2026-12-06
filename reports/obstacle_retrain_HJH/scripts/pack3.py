import sys, json, zipfile
from pathlib import Path
W = Path(sys.argv[1]); used = json.load(open(W / "pos/used.json")); neg = json.load(open(W / "neg/split.json"))["train"]
with zipfile.ZipFile(W / "extra_v3.zip", "w", zipfile.ZIP_STORED) as z:
    for n in used:
        z.write(W / "pos/images" / n, f"common/images/train/{n}"); z.write(W / "pos/labels" / (n[:-4] + ".txt"), f"common/labels/train/{n[:-4]}.txt")
    for n in neg:
        z.write(W / "neg/img" / n, f"common/images/train/{n}"); z.writestr(f"common/labels/train/{n[:-4]}.txt", "")
    for tag, top in (("p08", "common"), ("p10", "p10")):
        for m in json.load(open(W / f"neg3_{tag}/meta.json")):
            z.write(W / f"neg3_{tag}" / m["name"], f"{top}/images/train/{m['name']}"); z.writestr(f"{top}/labels/train/{m['name'][:-4]}.txt", "")
print(round((W / "extra_v3.zip").stat().st_size / 1e6, 1), "MB")
