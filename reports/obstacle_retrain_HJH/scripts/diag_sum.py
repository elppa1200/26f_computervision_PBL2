import sys, json, collections
rows = json.load(open(sys.argv[1]))
fr = [r for r in rows if r["model"] == "_frame"]
nA = collections.Counter(r["vid"] for r in fr if r["type"] == "A"); nB = sum(1 for r in fr if r["type"] == "B")
print("검사 프레임: A", sum(nA.values()), "B", nB)
for model in sorted({r["model"] for r in rows} - {"_frame"}):
    print("==", model)
    for th in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
        d = [r for r in rows if r["model"] == model and r["conf"] >= th]
        hitf = {(r["vid"], r["f"]) for r in d if r["type"] == "A" and r["hit"]}
        fpA = sum(1 for r in d if r["type"] == "A" and not r["hit"] and r["onv"] < 0.5)
        fpB = sum(1 for r in d if r["type"] == "B" and r["onv"] < 0.5)
        fpBf = len({(r["vid"], r["f"]) for r in d if r["type"] == "B" and r["onv"] < 0.5})
        per = " ".join(f"{v[2:9]}:{sum(1 for h in hitf if h[0] == v)}/{nA[v]}" for v in sorted(nA))
        print(f"conf>={th}: 라바콘 잡은 프레임 {len(hitf)}/{sum(nA.values())} ({len(hitf)/sum(nA.values()):.0%}) | B 헛검출 상자 {fpB} (프레임 {fpBf}/{nB}) | A 구역 엉뚱한 상자 {fpA} | {per}")
