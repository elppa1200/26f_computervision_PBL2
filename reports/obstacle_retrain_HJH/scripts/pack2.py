import sys, json, random, zipfile
from pathlib import Path
W = Path(sys.argv[1]); random.seed(3)
pos = sorted((W / "pos/images").glob("*.jpg")); pick = random.sample(pos, 1300)
neg = json.load(open(W / "neg/split.json"))["train"]
with zipfile.ZipFile(W / "extra_v2.zip", "w", zipfile.ZIP_STORED) as z:
    for f in pick:
        z.write(f, f"images/train/{f.name}"); z.write(W / "pos/labels" / (f.stem + ".txt"), f"labels/train/{f.stem}.txt")
    for n in neg:
        z.write(W / "neg/img" / n, f"images/train/{n}"); z.writestr(f"labels/train/{n[:-4]}.txt", "")
json.dump([f.name for f in pick], open(W / "pos/used.json", "w"))
print(len(pick), len(neg), round((W / "extra_v2.zip").stat().st_size / 1e6, 1), "MB")
