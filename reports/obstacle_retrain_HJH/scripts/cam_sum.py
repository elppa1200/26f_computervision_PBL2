import sys, json
for p in sys.argv[1:]:
    rows = json.load(open(p))
    for model in sorted({r["model"] for r in rows} - {"_frame"}):
        d = [r for r in rows if r["model"] == model and r["conf"] >= 0.3]
        out = []
        for cam in ("009", "072", "109"):
            nA = sum(1 for r in rows if r["model"] == "_frame" and r["type"] == "A" and r["vid"][2:5] == cam)
            hit = len({(r["vid"], r["f"]) for r in d if r["type"] == "A" and r["hit"] and r["vid"][2:5] == cam})
            fp = sum(1 for r in d if r["type"] == "B" and r["onv"] < 0.5 and r["vid"][2:5] == cam)
            out.append(f"{cam}: 검출 {hit}/{nA}, B 헛검출 {fp}")
        print(model, "|", " | ".join(out))
