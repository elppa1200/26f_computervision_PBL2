import sys, json, shutil, zipfile
from pathlib import Path
W = Path(sys.argv[1]); meta = [m for m in json.load(open(W / "neg/meta.json")) if m["day"] == "20221208"]
clips = sorted({m["clip"] for m in meta}); cut = clips[int(len(clips) * 0.8)]
tr = [m for m in meta if m["clip"] < cut]; ho = [m for m in meta if m["clip"] >= cut]
print("학습용", len(tr), "보류(평가용)", len(ho), "| 경계 클립", cut)
json.dump(dict(train=[m["name"] for m in tr], holdout=[m["name"] for m in ho], holdout_clips=sorted({m["clip"] for m in ho})), open(W / "neg/split.json", "w"))
with zipfile.ZipFile(W / "neg_p08_train.zip", "w", zipfile.ZIP_STORED) as z:
    for m in tr:
        z.write(W / "neg/img" / m["name"], f"images/train/{m['name']}")
        z.writestr(f"labels/train/{m['name'][:-4]}.txt", "")
print((W / "neg_p08_train.zip").stat().st_size / 1e6, "MB")
