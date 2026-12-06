"""정답 있는 시스템 시험 영상 만들기: 실제 국도 CCTV 클립 이어 붙이기 + 장애물 합성 + 채점.

AI Hub 국도 CCTV는 카메라마다 이상주행이 거의 같은 자리에서 일어난다.
같은 카메라·같은 자리 클립 몇 개를 시간순으로 이어 붙이면 '같은 자리에서 여러 대가 이상주행하는 실제 영상'이 되고,
그 자리에 장애물 그림을 합성하면 정답(이상주행 위치·시간, 장애물 위치)을 모두 아는 시험 영상이 된다.

영상 종류 (공정한 비교를 위한 4가지)
    A: 이상주행 O + 장애물 O  → 경보가 떠야 함
    B: 이상주행 O + 장애물 X  → 경보가 뜨면 안 됨 (그냥 차선변경을 위험으로 착각하나)
    C: 정상주행   + 장애물 X  → 경보가 뜨면 안 됨 (평소 헛경보)
    D: 정상주행   + 장애물 O  → 설계상 못 찾음 (차가 반응 안 한 장애물은 못 찾는다는 한계를 숫자로)

사용
    python -m anomaly.make_testset plan CACHE plan.csv --available available.csv
    python -m anomaly.make_testset render plan.csv IMAGES CACHE OUT
    (OUT/영상ID.mp4 마다 시스템 실행 → RUNS/영상ID/ 에 alerts.json, motion_events.csv)
    python -m anomaly.make_testset score OUT RUNS
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 10.0


# ---------------------------------------------------------------------------
# 1) 계획: 어떤 클립을 어떤 순서로 이어 붙이고, 장애물을 어디에 둘지
# ---------------------------------------------------------------------------
def _load(cache: Path):
    clips = pd.read_csv(cache / "clips.csv", dtype={"cctv_id": str})
    obj = pd.read_parquet(cache / "objects.parquet",
                          columns=["clip_id", "frame", "obj_id", "x1", "y1", "x2", "y2", "foot_x", "foot_y", "code", "category"])
    return clips, obj


def obstacle_candidates(obj: pd.DataFrame) -> pd.DataFrame:
    """이상주행 차마다 '피하기 시작한 지점에서 원래 가던 방향으로 차 1.5대 길이 앞'을 장애물 후보로."""
    rows = []
    for (cid, oid), t in obj.groupby(["clip_id", "obj_id"]):
        ev = t[t.code.str.startswith("an")]
        if ev.empty:
            continue
        t = t.sort_values("frame")
        s = ev.sort_values("frame").iloc[0]
        pre = t[t.frame < s.frame]
        p0 = pre[["foot_x", "foot_y"]].to_numpy()[0] if len(pre) >= 2 else None
        p1 = np.array([s.foot_x, s.foot_y])
        if p0 is None or np.hypot(*(p1 - p0)) < 3:
            e3 = ev.sort_values("frame")[["foot_x", "foot_y"]].to_numpy()[:4]
            p0, p1 = e3[0], e3[-1]
        d = p1 - p0
        n = np.hypot(*d)
        if n < 1:
            continue
        bh = float((t.y2 - t.y1).median())
        cand = np.array([s.foot_x, s.foot_y]) + d / n * 1.5 * bh
        rows.append((cid, oid, cand[0], cand[1], s.foot_x, s.foot_y))
    return pd.DataFrame(rows, columns=["clip_id", "obj_id", "ox", "oy", "sx", "sy"])


def plan(cache: Path, available: Path | None, per_video: int = 4, videos: int = 2,
         radius: float = 0.08, obs_scale: float = 0.5, seed: int = 0, shift: bool = False) -> pd.DataFrame:
    clips, obj = _load(cache)
    if available is not None:
        av = pd.read_csv(available)
        ok = set(av[av["complete"].astype(str).str.lower() == "true"].clip_id)
        clips = clips[clips.clip_id.isin(ok)]
    clips = clips.assign(session=clips.date.astype(str) + "_" + clips.time.astype(str).str[:2])
    obj = obj[obj.clip_id.isin(clips.clip_id)]
    cand = obstacle_candidates(obj).merge(clips[["clip_id", "width", "height"]], on="clip_id")
    out = []
    for (cam, w, h), g in clips.groupby(["cctv_id", "width", "height"]):
        ab = g[g.label != "normal"]
        cc = cand[cand.clip_id.isin(ab.clip_id)]
        if cc.empty:
            continue
        # 이 카메라에서 이상주행이 가장 많이 몰린 자리 (화면 비율 좌표)
        cen = cc.groupby("clip_id")[["sx", "sy"]].median() / [w, h]
        p = cen.to_numpy()
        dist = np.hypot(*(p[:, None, :] - p[None, :, :]).transpose(2, 0, 1))
        members = cen.index[dist[(dist < radius).sum(1).argmax()] < radius]
        if len(members) < per_video * 2:
            continue
        hot = cc[cc.clip_id.isin(members)]
        ox, oy = float(hot.ox.median()), float(hot.oy.median())
        # 장애물 크기: 그 근처 차 폭의 obs_scale 배 (0.5 ≈ 90cm: 큰 상자·떨어진 짐 정도. 40cm 상자는 0.22)
        near = obj[obj.clip_id.isin(g.clip_id)]
        near = near[np.hypot(near.foot_x - ox, near.foot_y - oy) < radius * w]
        obs_w = max(10.0, float((near.x2 - near.x1).median() * obs_scale)) if len(near) else 12.0
        # (예전 방식, shift=True) 정상 차가 가장 덜 지나가는 자리로 옆으로 옮김 → 도로 밖으로 나가는 경우가 많았음.
        # 지금은 이상주행 차가 피한 자리에 그대로 두고, 차가 장애물 위를 지나가는 장면은 render 에서 잘라냄.
        if shift and len(near):
            cw, ch = float((near.x2 - near.x1).median()), float((near.y2 - near.y1).median())
            normal = obj[obj.clip_id.isin(g.clip_id) & (obj.code == "n8")]
            best = None
            for dx in np.linspace(-1.5, 1.5, 7):
                for dy in np.linspace(-1.0, 1.0, 5):
                    px, py = ox + dx * cw, oy + dy * ch
                    cover = int(((normal.x1 <= px + obs_w / 2) & (normal.x2 >= px - obs_w / 2) &
                                 (normal.y1 <= py) & (normal.y2 >= py - obs_w * 0.6)).sum())
                    key = (cover, abs(dx) + abs(dy))
                    if best is None or key < best[0]:
                        best = (key, px, py)
            ox, oy = best[1], best[2]
        # 같은 촬영 회차끼리 시간순으로 묶어 밝기 차이를 줄임
        ab_m = ab[ab.clip_id.isin(members)].sort_values(["date", "time", "clip_id"])
        chunks = [ab_m.clip_id.iloc[i:i + per_video].tolist() for i in range(0, len(ab_m) - per_video + 1, per_video)]
        nm = g[g.label == "normal"].sort_values(["date", "time", "clip_id"])
        nchunks = [nm.clip_id.iloc[i:i + per_video].tolist() for i in range(0, len(nm) - per_video + 1, per_video)]
        plan_ab = [("A", c) for c in chunks[0:2 * videos:2]] + [("B", c) for c in chunks[1:2 * videos:2]]
        plan_n = [("C", c) for c in nchunks[0:2 * videos:2]] + [("D", c) for c in nchunks[1:2 * videos:2]]
        for k, (typ, ids) in enumerate(plan_ab + plan_n):
            vid = f"{typ}_{cam[-3:]}_{w}_{k:02d}"
            for order, cid in enumerate(ids):
                out.append(dict(video_id=vid, type=typ, cctv_id=cam, width=w, height=h, order=order, clip_id=cid,
                                obs_x=round(ox, 1), obs_y=round(oy, 1), obs_w=round(obs_w, 1),
                                obstacle=typ in ("A", "D")))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 2) 만들기: 이어 붙이기 + 장애물 합성(지나가는 차에 가려지게) + 정답 저장
# ---------------------------------------------------------------------------
def box_sprite(w: int) -> tuple[np.ndarray, np.ndarray]:
    """종이 상자 그림 (BGR, 알파). 앞면 + 윗면 + 테이프"""
    import cv2
    w = max(6, int(round(w)))
    fh, th = max(4, int(w * 0.55)), max(2, int(w * 0.3))
    H = fh + th
    img = np.zeros((H, w, 3), np.uint8)
    a = np.zeros((H, w), np.float32)
    front = np.array([[0, th], [w - 1, th], [w - 1, H - 1], [0, H - 1]], np.int32)
    top = np.array([[0, th], [int(w * 0.18), 0], [w - 1, 0], [w - 1, th]], np.int32)
    cv2.fillPoly(img, [front], (95, 140, 185)); cv2.fillPoly(a, [front], 1.0)
    cv2.fillPoly(img, [top], (125, 170, 210)); cv2.fillPoly(a, [top], 1.0)
    if w >= 14:
        cv2.line(img, (w // 2, th), (w // 2, H - 1), (70, 105, 140), max(1, w // 14))
        cv2.line(img, (int(w * 0.18) // 2 + w // 2 - int(w * 0.09), 0), (w // 2, th), (70, 105, 140), max(1, w // 14))
    cv2.polylines(img, [front, top], True, (55, 80, 105), 1)
    return img, a


def load_png_sprite(path: Path, w: float, h: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """배경 투명 PNG 를 폭 w (또는 높이 h 가 주어지면 높이 h) 에 맞춰 줄인다."""
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    scale = (max(6, int(round(h))) / im.shape[0]) if h else (max(6, int(round(w))) / im.shape[1])
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if im.shape[2] == 4:
        return im[:, :, :3].copy(), im[:, :, 3].astype(np.float32) / 255
    return im, np.ones(im.shape[:2], np.float32)


def paste(frame: np.ndarray, bg: np.ndarray, spr: np.ndarray, alpha: np.ndarray, cx: float, by: float,
          diff_thr: int = 28, cars=None) -> tuple[int, int, int, int]:
    """밑변 가운데가 (cx, by)에 오게 붙인다. 배경과 달라진 곳(=지나가는 차)에는 안 붙여서 차가 상자를 가리게.
    cars: 이 프레임의 라벨 차 상자 [(x1,y1,x2,y2), ...]. 주면 차 상자 안에서만 가린다.
    (배경은 클립 전체 프레임의 중앙값이라, 그 자리에 차가 오래 서 있거나 화면이 흔들린 클립에서는
     차가 없는데도 배경과 달라 보여 장애물이 통째로 지워졌다. 개발용 A 영상 프레임 18%에서 절반 넘게 지워졌는데
     차 상자가 실제로 겹친 프레임은 9% 였음.)"""
    import cv2
    H, W = frame.shape[:2]
    h, w = alpha.shape
    x1, y1 = int(round(cx - w / 2)), int(round(by - h))
    # 그림자 (상자 밑변에 얇고 옅게)
    sh = np.zeros((max(2, h // 5), w + 2), np.float32)
    cv2.ellipse(sh, (sh.shape[1] // 2, sh.shape[0] // 2), (sh.shape[1] // 2, max(1, sh.shape[0] // 2)), 0, 0, 360, 0.25, -1)
    layers = [(np.zeros(sh.shape + (3,), np.uint8), sh, x1 - 1, int(by) - sh.shape[0] // 2), (spr, alpha, x1, y1)]
    for img, al, lx, ly in layers:
        ax1, ay1, ax2, ay2 = max(0, lx), max(0, ly), min(W, lx + al.shape[1]), min(H, ly + al.shape[0])
        if ax1 >= ax2 or ay1 >= ay2:
            continue
        sub = al[ay1 - ly:ay2 - ly, ax1 - lx:ax2 - lx].copy()
        fg = np.abs(frame[ay1:ay2, ax1:ax2].astype(int) - bg[ay1:ay2, ax1:ax2].astype(int)).max(2) > diff_thr
        fg = cv2.dilate(fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if cars is not None:
            inc = np.zeros_like(fg)
            for bx1, by1, bx2, by2 in cars:
                inc[max(0, int(by1) - ay1):max(0, int(np.ceil(by2)) - ay1), max(0, int(bx1) - ax1):max(0, int(np.ceil(bx2)) - ax1)] = True
            fg &= inc
        sub[fg] = 0
        src = img[ay1 - ly:ay2 - ly, ax1 - lx:ax2 - lx].astype(np.float32)
        dst = frame[ay1:ay2, ax1:ax2].astype(np.float32)
        frame[ay1:ay2, ax1:ax2] = (dst * (1 - sub[..., None]) + src * sub[..., None]).astype(np.uint8)
    return x1, y1, x1 + w, y1 + h


def _frames(d: Path) -> list[tuple[int, Path]]:
    out = []
    for p in d.iterdir():
        if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            try:
                out.append((int(p.stem.rsplit("_", 1)[1]), p))
            except (IndexError, ValueError):
                pass
    return sorted(out)


def _clear_window(fnos: list[int], lab: pd.DataFrame, ox: float, oy: float, ow: float, min_frames: int = 20):
    """장애물 밑변 (ox, oy) 를 어떤 차의 아랫부분도 덮지 않는 프레임이 이어진 구간 중
    이상주행 프레임이 가장 많은 구간 [i, j) (클립 안 순서). 이상주행 장면이 없거나 너무 짧으면 None."""
    h = lab.y2 - lab.y1
    over = lab[(lab.x1 - ow / 2 <= ox) & (ox <= lab.x2 + ow / 2) & (lab.y2 - 0.4 * h <= oy) & (oy <= lab.y2 + 0.1 * h)]
    bad = set(over.frame)
    ab = set(lab[lab.code.str.startswith("an")].frame)
    best, i = None, 0
    while i < len(fnos):
        if fnos[i] in bad:
            i += 1
            continue
        j = i
        while j < len(fnos) and fnos[j] not in bad:
            j += 1
        n_ab = sum(f in ab for f in fnos[i:j])
        if j - i >= min_frames and n_ab > 0 and (best is None or (n_ab, j - i) > best[0]):
            best = ((n_ab, j - i), i, j)
        i = j
    return None if best is None else (best[1], best[2])


def render(plan_df: pd.DataFrame, images: Path, cache: Path, out: Path, obstacle_png: Path | None = None,
           obs_height: float | None = None, obs_scale: float = 0.5, trim: bool = True, min_s: float = 1.0) -> None:
    """obs_height: 장애물 높이 = 주변 승용차 폭 × 이 값 (PNG 일 때). 승용차 폭 1.8m 기준 0.4 ≈ 70cm 라바콘.
    plan 의 obs_w 는 '주변 차 폭 × obs_scale' 이라 승용차 폭 = obs_w / obs_scale.
    trim: 클립마다 장애물 자리를 차가 밟고 지나가지 않는 가장 긴 구간(이상주행 장면 포함, min_s 초 이상)만 씀."""
    import cv2
    from .gt_tracks import link_clip
    out.mkdir(parents=True, exist_ok=True)
    _, obj = _load(cache)
    obj = obj[obj.clip_id.isin(plan_df.clip_id)]
    index = []
    for vid, p in plan_df.groupby("video_id", sort=True):
        p = p.sort_values("order")
        r0 = p.iloc[0]
        W, H = int(r0.width), int(r0.height)
        has_obs = bool(r0.obstacle)
        obs_h = obs_height * r0.obs_w / obs_scale if (obstacle_png and obs_height) else None
        spr, al = (load_png_sprite(obstacle_png, r0.obs_w, obs_h) if obstacle_png else box_sprite(r0.obs_w)) if has_obs else (None, None)
        writer = cv2.VideoWriter(str(out / f"{vid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        vf, cuts, events, normals, clip_info, gt_rows, obs_box, missing, dropped = 0, [], [], [], [], [], None, [], []
        preview = None
        for cid in p.clip_id:
            frames = _frames(images / cid)
            if not frames:
                missing.append(cid)
                continue
            imgs = [cv2.imread(str(fp)) for _, fp in frames]
            imgs = [im if im.shape[1] == W and im.shape[0] == H else cv2.resize(im, (W, H)) for im in imgs]
            bg = np.median(np.stack(imgs[:: max(1, len(imgs) // 25)]), axis=0).astype(np.uint8)
            if trim:                                   # 장애물 자리를 차가 밟고 지나가는 장면은 잘라냄 (A·B 똑같이)
                keep = _clear_window([f for f, _ in frames], obj[obj.clip_id == cid], r0.obs_x, r0.obs_y, r0.obs_w,
                                     min_frames=int(min_s * FPS))
                if keep is None:
                    dropped.append(cid)
                    continue
                frames = frames[keep[0]:keep[1]]
                imgs = imgs[keep[0]:keep[1]]
            fmap = {fno: vf + k for k, (fno, _) in enumerate(frames)}
            if vf > 0:
                cuts.append(vf)
            clip_info.append(dict(clip_id=cid, start=vf, n_frames=len(frames)))
            cars = obj[obj.clip_id == cid].groupby("frame")[["x1", "y1", "x2", "y2"]].apply(lambda d: d.values.tolist()).to_dict()
            for k, im in enumerate(imgs):
                if has_obs:
                    obs_box = paste(im, bg, spr, al, r0.obs_x, r0.obs_y, cars=cars.get(frames[k][0], []))
                writer.write(im)
                if preview is None and k == len(imgs) // 2:
                    preview = im.copy()
            lab = obj[obj.clip_id == cid].sort_values(["frame", "obj_id"]).copy()
            # AI Hub 라벨의 차 번호는 프레임마다 바뀌는 경우가 있어, 같은 차끼리 이어 붙인 번호로 바꾼다 (gt_tracks).
            # 안 바꾸면 차 1대의 이상주행이 1프레임짜리 여러 대로 쪼개져 '차 단위' 채점이 틀어진다.
            lab = lab[(lab.x2 > lab.x1) & (lab.y2 > lab.y1)]
            lab["obj_id"] = link_clip(lab)
            lab["vframe"] = lab.frame.map(fmap)
            lab = lab.dropna(subset=["vframe"])
            for (oid, kind), t in lab.assign(kind=lab.code.str[:2]).groupby(["obj_id", "kind"]):
                if kind not in ("an", "n1", "n2", "n3", "n4", "n5", "n6", "n7") or t.code.iloc[0] == "n8":
                    continue
                rec = dict(clip_id=cid, obj_id=int(oid), code=t.code.iloc[0], start=int(t.vframe.min()), end=int(t.vframe.max()))
                (events if kind == "an" else normals).append(rec)
            lab["vid_obj"] = cid + "#" + lab.obj_id.astype(str)
            gt_rows.append(lab[["vframe", "vid_obj", "x1", "y1", "x2", "y2", "code"]])
            vf += len(frames)
        writer.release()
        if gt_rows:
            pd.concat(gt_rows).astype({"vframe": int}).to_parquet(out / f"{vid}_objects.parquet")
        gt = dict(video_id=vid, type=r0.type, cctv_id=r0.cctv_id, fps=FPS, size=[W, H], n_frames=vf,
                  obstacle=dict(present=has_obs, box=list(obs_box) if obs_box else None,
                                point=[r0.obs_x, r0.obs_y], width_px=r0.obs_w,
                                kind=Path(obstacle_png).stem if obstacle_png else "box",
                                height_px=int(al.shape[0]) if has_obs else None),
                  clips=clip_info, cuts=cuts, abnormal_events=events, normal_maneuvers=normals, missing_clips=missing,
                  dropped_clips=dropped, trimmed=trim)
        (out / f"{vid}.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1), encoding="utf-8")
        if preview is not None:
            if obs_box:
                cv2.rectangle(preview, obs_box[:2], obs_box[2:], (0, 255, 0), 1)
            cv2.imwrite(str(out / f"{vid}_preview.jpg"), preview)
        index.append(dict(video_id=vid, type=r0.type, cctv_id=r0.cctv_id, frames=vf, seconds=vf / FPS,
                          abnormal_vehicles=len(events), normal_maneuvers=len(normals), missing=len(missing)))
        print(f"{vid}: {vf / FPS:.1f}초, 이상주행 차 {len(events)}대, 장애물 {'있음' if has_obs else '없음'}"
              + (f", 뺀 클립 {len(dropped)}개" if dropped else ""), flush=True)
    pd.DataFrame(index).to_csv(out / "videos.csv", index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# 3) 채점: 시스템 결과(alerts.json, motion_events.csv) ↔ 정답
# ---------------------------------------------------------------------------
def _f1(tp, fp, fn):
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(TP=tp, FP=fp, FN=fn, 정밀도=round(p, 3), 재현율=round(r, 3), F1=round(2 * p * r / max(p + r, 1e-9), 3))


def _hits_obstacle(det, gtbox, margin: float = 0.5, min_px: float = 6.0) -> bool:
    """찾은 물체 박스가 진짜 장애물 박스(사방으로 50%, 최소 6px 넓힘)와 겹치면 맞음."""
    gx1, gy1, gx2, gy2 = gtbox
    mx, my = max(min_px, (gx2 - gx1) * margin), max(min_px, (gy2 - gy1) * margin)
    x1, y1, x2, y2 = det
    return x1 < gx2 + mx and x2 > gx1 - mx and y1 < gy2 + my and y2 > gy1 - my


def score(gt_dir: Path, runs: Path, before_s: float = 0.5, after_s: float = 1.0, cut_s: float = 1.0):
    per_video, ev_rows = [], []
    for gp in sorted(gt_dir.glob("*.json")):
        gt = json.loads(gp.read_text(encoding="utf-8"))
        if "video_id" not in gt:                     # _lanes.json 같은 다른 설정 파일
            continue
        vid, fps = gt["video_id"], gt["fps"]
        rd = runs / vid
        if not rd.exists():
            continue
        alerts = json.loads((rd / "alerts.json").read_text(encoding="utf-8")) if (rd / "alerts.json").exists() else []
        # ① 위험 경보: 경보에서 찾은 장애물 박스가 진짜 장애물과 겹쳐야 맞음
        #    (경보 구역 안에 장애물이 있기만 하면 맞다고 보면, 엉뚱한 물체를 찾아도 맞음으로 세져서 안 됨)
        ob = gt["obstacle"]
        hit = False
        if ob["present"] and ob["box"]:
            for a in alerts:
                if any(_hits_obstacle(o["box"], ob["box"]) for o in a.get("obstacles", [])):
                    hit = True
                    first = a["time_sec"]
                    break
        wrong = len(alerts) > 0 and not hit
        first_ev = min((e["start"] for e in gt["abnormal_events"]), default=None)
        per_video.append(dict(video_id=vid, type=gt["type"], 경보수=len(alerts), 장애물=ob["present"], 맞음=hit,
                              엉뚱한경보=wrong,
                              경보까지_초=round(first - first_ev / fps, 2) if hit and first_ev is not None else None))
        # ② 이상주행(움직임 규칙): 정답 차의 이상주행 구간 ±여유 안에서, 그 차 박스 근처에 판정이 나면 맞음
        mp = rd / "motion_events.csv"
        pred = pd.read_csv(mp) if mp.exists() else pd.DataFrame(columns=["frame", "x", "y", "type"])
        objs = pd.read_parquet(gp.with_name(f"{vid}_objects.parquet")) if gp.with_name(f"{vid}_objects.parquet").exists() else None
        near_cut = np.array([any(0 <= f - c < cut_s * fps for c in gt["cuts"]) for f in pred.frame]) if len(pred) else np.zeros(0, bool)
        used = np.zeros(len(pred), bool)
        kinds = [("an", e) for e in gt["abnormal_events"]] + [("n", e) for e in gt["normal_maneuvers"]]
        for kind, e in kinds:
            key = f"{e['clip_id']}#{e['obj_id']}"
            o = objs[objs.vid_obj == key] if objs is not None else None
            found = False
            for i, r in enumerate(pred.itertuples()):
                if used[i] or not (e["start"] - before_s * fps <= r.frame <= e["end"] + after_s * fps):
                    continue
                if o is not None and len(o):
                    b = o.iloc[(o.vframe - r.frame).abs().argmin()]
                    mw, mh = (b.x2 - b.x1) * 0.5, (b.y2 - b.y1) * 0.5
                    if not (b.x1 - mw <= r.x <= b.x2 + mw and b.y1 - mh <= r.y <= b.y2 + mh):
                        continue
                used[i] = True
                found = True
                ev_rows.append(dict(video_id=vid, kind=kind, code=e["code"], pred_type=r.type))
                break
            if kind == "an":
                ev_rows.append(dict(video_id=vid, kind="an_gt", code=e["code"], found=found))
        for i, r in enumerate(pred.itertuples()):
            if not used[i]:
                ev_rows.append(dict(video_id=vid, kind="cut" if near_cut[i] else "fp", code="", pred_type=r.type))
    pv = pd.DataFrame(per_video)
    ev = pd.DataFrame(ev_rows)
    if pv.empty:
        raise SystemExit("채점할 결과가 없음: RUNS/영상ID/alerts.json 확인")
    tp = int((pv.장애물 & pv.맞음).sum())
    fn = int((pv.장애물 & ~pv.맞음).sum())
    fp = int((~pv.장애물 & (pv.경보수 > 0)).sum() + (pv.장애물 & pv.엉뚱한경보).sum())
    res = {"위험 경보(영상 단위, 장애물 있는 A+D 기준)": _f1(tp, fp, fn)}
    ad = pv[pv.type == "A"]
    res["A만(이상주행+장애물)"] = _f1(int(ad.맞음.sum()), int(ad.엉뚱한경보.sum()) + int((pv.type.isin(["B", "C"]) & (pv.경보수 > 0)).sum()),
                                 int((~ad.맞음).sum()))
    res["종류별 경보 영상 비율"] = pv.groupby("type").apply(lambda d: round(float((d.경보수 > 0).mean()), 3), include_groups=False).to_dict()
    res["경보까지 걸린 시간(초, 첫 이상주행부터)"] = pd.to_numeric(pv.경보까지_초, errors="coerce").dropna().describe().round(2).to_dict()
    if not ev.empty:
        g = ev[ev.kind == "an_gt"].astype({"found": bool})
        n_match = int((ev.kind == "an").sum())
        n_fp = int((ev.kind == "fp").sum()) + int((ev.kind == "n").sum())
        res["이상주행 판정(차 단위)"] = _f1(n_match, n_fp, int(len(g) - g.found.sum()))
        res["정상 차선변경을 이상으로 잡은 수"] = int((ev.kind == "n").sum())
        res["이어붙인 경계 직후 판정(채점 제외)"] = int((ev.kind == "cut").sum())
        res["시나리오별 이상주행 재현율"] = g.groupby("code").found.mean().round(3).to_dict()
    return res, pv, ev


def write_lanes(videos: Path, cache: Path) -> int:
    """시험 영상마다 구간(클립)별 차선 설정 {영상ID}_lanes.json 을 만든다 (anomaly.system_lane 용).
    국도 CCTV 는 같은 카메라라도 클립마다 방향·확대가 달라 차선 위치가 바뀌므로 클립마다 따로 둔다.
    차선은 카메라 설치 때 한 번 그리는 설정값이고, 시험에서는 AI Hub 차선 라벨에서 가져온다 (차량 행동 정답은 안 씀)."""
    lanes = pd.read_parquet(cache / "lanes.parquet")
    clips = pd.read_csv(cache / "clips.csv", dtype={"cctv_id": str}).set_index("clip_id")
    n = 0
    for gp in sorted(videos.glob("*.json")):
        gt = json.loads(gp.read_text(encoding="utf-8"))
        if "clips" not in gt or "video_id" not in gt:
            continue
        segs = []
        for c in gt["clips"]:
            g = lanes[lanes.clip_id == c["clip_id"]]
            lines = [dict(line_id=int(lid), type=t.line_type.iloc[0], color=t.color.iloc[0],
                          points=t.sort_values("pt")[["x", "y"]].round(1).values.tolist())
                     for lid, t in g.groupby("line_id")]
            info = clips.loc[c["clip_id"]]
            segs.append(dict(start=int(c["start"]), clip_id=c["clip_id"], width=int(info.width),
                             height=int(info.height), lines=lines))
        (videos / f"{gt['video_id']}_lanes.json").write_text(
            json.dumps(dict(camera=gt["cctv_id"], segments=segs), ensure_ascii=False), encoding="utf-8")
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="정답 있는 시스템 시험 영상 만들기·채점")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan"); s.add_argument("cache"); s.add_argument("out_csv")
    s.add_argument("--available", default=None, help="spanzip list 결과 csv (이미지가 있는 클립만 사용)")
    s.add_argument("--per-video", type=int, default=4, help="영상 하나에 이어 붙일 클립 수")
    s.add_argument("--videos", type=int, default=2, help="카메라마다 종류별 영상 수")
    s.add_argument("--radius", type=float, default=0.08, help="같은 자리로 볼 반경 (화면 비율)")
    s.add_argument("--obs-scale", type=float, default=0.5, help="장애물 폭 = 주변 차 폭 × 이 값")
    s.add_argument("--shift", action="store_true", help="(예전 방식) 정상 차가 덜 지나가는 자리로 장애물을 옆으로 옮김")
    r = sub.add_parser("render"); r.add_argument("plan_csv"); r.add_argument("images"); r.add_argument("cache"); r.add_argument("out")
    r.add_argument("--obstacle-png", default=None, help="장애물 사진(배경 투명 PNG). 없으면 종이 상자 그림")
    r.add_argument("--no-trim", action="store_true", help="(예전 방식) 차가 장애물 자리를 지나가는 장면도 그대로 씀")
    r.add_argument("--obstacle-height", type=float, default=None,
                   help="PNG 장애물 높이 = 주변 승용차 폭 × 이 값 (0.4 ≈ 70cm 라바콘, 1.0 ≈ 1.8m). 없으면 폭 기준")
    c = sub.add_parser("score"); c.add_argument("gt_dir"); c.add_argument("runs")
    ln = sub.add_parser("lanes", help="시험 영상마다 구간별 차선 설정(_lanes.json) 만들기")
    ln.add_argument("videos"); ln.add_argument("cache")
    a = ap.parse_args()
    if a.cmd == "plan":
        df = plan(Path(a.cache), Path(a.available) if a.available else None, a.per_video, a.videos, a.radius, a.obs_scale,
                  shift=a.shift)
        df.to_csv(a.out_csv, index=False, encoding="utf-8-sig")
        v = df.drop_duplicates("video_id")
        print(f"영상 {len(v)}개 계획 → {a.out_csv}")
        print("  종류별:", v.type.value_counts().sort_index().to_dict())
        print("  카메라별:", v.cctv_id.value_counts().to_dict())
    elif a.cmd == "render":
        render(pd.read_csv(a.plan_csv, dtype={"cctv_id": str}), Path(a.images), Path(a.cache), Path(a.out),
               Path(a.obstacle_png) if a.obstacle_png else None, a.obstacle_height, trim=not a.no_trim)
    elif a.cmd == "lanes":
        print(f"차선 설정 {write_lanes(Path(a.videos), Path(a.cache))}개 → {a.videos}")
    else:
        res, pv, ev = score(Path(a.gt_dir), Path(a.runs))
        Path(a.runs, "score.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        pv.to_csv(Path(a.runs, "score_videos.csv"), index=False, encoding="utf-8-sig")
        print(json.dumps(res, ensure_ascii=False, indent=1))
        print("\n[영상별]\n" + pv.to_string(index=False))


if __name__ == "__main__":
    main()
