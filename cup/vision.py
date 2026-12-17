"""Head-camera perception adapter for Pixel Code Policy."""

from types import FunctionType, MethodType

import cv2
import numpy as np


def checked(k):
    if (
        len(k) != 4
        or not np.isfinite(k).all()
        or not (
            0 < k[0] <= 26 and 0 <= k[1] <= 1 and 0.5 <= k[2] <= 1 and 0 <= k[3] <= 1
        )
    ):
        raise ValueError("knobs")
    return tuple(map(float, k))


def edge(d, ratio, strength):
    if not d.get("valid") or not strength:
        return d
    x, _y, w, h = d["box"]
    if x != 0 or not d["clipped"] or not 0.45 <= w / h < ratio or not 0.6 < ratio < 1.1:
        return d
    anchor = d["control_xy"].copy()
    anchor[0] -= strength * min(0.35 * h, ratio * h - w)
    return dict(d, control_xy=anchor)


def centers(im, det):
    h, s, _v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
    out = []
    for name, lo, hi in [("vessel", 92, 118), ("target", 12, 38)]:
        x, y, w, b = det[name]["box"]
        sl = np.s_[y : y + b, x : x + w]
        mask = (
            (h[sl] >= lo) & (h[sl] <= hi) & (s[sl] >= (55 if name == "vessel" else 12))
        )
        out.append(float(np.median(h[sl][mask])))
    return np.array(out)


def rank(rgb, key, knobs):
    widen, weight, minimum = knobs
    if not (0 < widen <= 26 and 0 <= weight <= 1 and 0.5 <= minimum <= 1):
        raise ValueError("invalid knobs")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv.astype(np.float32))
    cup = key == "vessel"
    lo, hi = (92, 118) if cup else (12, 38)
    dist = np.minimum(abs(h - (lo + hi) / 2), 180 - abs(h - (lo + hi) / 2))
    dist = np.maximum(0, dist - (hi - lo) / 2)
    roi = (np.arange(len(h))[:, None] >= 40) & (
        np.arange(len(h))[:, None] < len(h) - 10
    )
    gate = (
        (s >= 55) & (v >= 65) if cup else (s >= 12) & (s <= 75) & (v >= 80) & (v <= 230)
    )
    mask = np.uint8(roi & gate & (dist <= widen))
    n, labels, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    choices = []
    for j in range(1, n):
        x, y, w, b, area = map(int, stats[j])
        if area < 10 or min(w, b) < 3:
            continue
        edge = x == 0 or x + w == rgb.shape[1]
        m = labels == j
        contour = max(
            cv2.findContours(np.uint8(m), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
                0
            ],
            key=cv2.contourArea,
        )
        circ = min(
            1.0,
            4
            * np.pi
            * cv2.contourArea(contour)
            / max(1, cv2.arcLength(contour, True) ** 2),
        )
        compact = area / (w * b)
        shape = 0.5 * compact + 0.5 * (compact if edge else circ)
        color = 1.0 - float(dist[m].mean()) / (2 * widen)
        size = min(1.0, area / 300, 4200 / area, b / 28, 80 / b, 90 / w)
        score = size * ((1 - weight) * color + weight * shape)
        xy = cent[j].copy()
        det = {
            "area": float(area),
            "valid": True,
            "box": [x, y, w, b],
            "xy": xy,
            "clipped": edge,
            "control_xy": np.array([x, xy[1]]) if cup else xy.copy(),
            "confidence": score,
            "circularity": circ,
        }
        if not cup:
            # Keep original independent colour agreement check; never fabricate it.
            L, A, B = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
            k, _, st, centers = cv2.connectedComponentsWithStats(
                np.uint8(roi & (B >= 132) & (L >= 80) & (L <= 230) & (A <= 134)), 8
            )
            det["color_agreement_px"] = (
                float(np.linalg.norm(centers[1 + np.argmax(st[1:, 4])] - xy))
                if k > 1
                else None
            )
            det["shape_supported"] = bool(score >= minimum)
        choices.append(det)
    choices.sort(key=lambda z: -z["confidence"])
    return choices


def rescue(im, raw, k, ref, limit, detect):
    # Estimate a common colour cast only when the two distinct objects agree.
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
    shifts = []
    picks = []
    for ix, key in enumerate(("vessel", "target")):
        c = rank(im, key, k[:3])
        if (
            not c
            or c[0]["confidence"] < k[2]
            or (len(c) > 1 and c[0]["confidence"] - c[1]["confidence"] <= 0.08)
        ):
            return raw
        d = c[0]
        picks.append(d)
        x, y, w, b = d["box"]
        sl = np.s_[y : y + b, x : x + w]
        sat = s[sl]
        mask = sat >= 55 if ix == 0 else (sat >= 12) & (sat <= 75)
        dh = (h[sl].astype(float) - ref[ix] + 90) % 180 - 90
        vals = dh[mask & (abs(dh) <= k[0] + 13)]
        if len(vals) < 0.5 * d["area"]:
            return raw
        shifts.append(float(np.median(vals)))
    if abs(shifts[0] - shifts[1]) > 5:
        return raw
    shift = round(np.mean(shifts))
    if abs(shift) > k[0] + 2:
        return raw
    adjusted = cv2.cvtColor(
        cv2.merge([((h.astype(int) - shift) % 180).astype("uint8"), s, v]),
        cv2.COLOR_HSV2RGB,
    )
    new = detect(adjusted)
    for key, pick in zip(("vessel", "target"), picks):
        d = new[key]
        if not d["valid"] or np.linalg.norm(d["xy"] - pick["xy"]) > 3:
            return raw
    t = new["target"]
    gap = t.get("color_agreement_px")
    if gap is None or gap > limit:
        return raw
    if np.linalg.norm(new["vessel"]["xy"] - t["xy"]) < 10:
        return raw
    # Require independent colour check; ranking provides continuous shape evidence.
    return dict(new, target=dict(t, shape_supported=True))


def attach(p, k, cal):
    k = checked(k)
    ref, ratio = cal
    if p.issued or p.memory.tick or hasattr(p, "vision_state"):
        raise ValueError("fresh instance only")
    p.vision_state = {"retry": False, "accepted": False, "edge": False}
    original = p.predict

    def wire(retry):
        mem = p.memory
        f = type(mem).update
        detect = f.__globals__["observation_features"]

        def measure(rgb):
            raw = detect(rgb)
            if retry and (mem.tick == 1 or p.vision_state["accepted"]):
                result = rescue(
                    rgb, raw, k, ref, mem.config.get("color_agreement_px", 0.75), detect
                )
                if mem.tick == 1:
                    p.vision_state["accepted"] = result is not raw
                raw = result
            if mem.tick == 1 or (p.stage == 0 and p.vision_state["edge"]):
                d = edge(raw["vessel"], ratio, k[3])
                p.vision_state["edge"] = d is not raw["vessel"]
                raw = dict(raw, vessel=d)
            return raw

        mem.update = MethodType(
            FunctionType(
                f.__code__,
                dict(f.__globals__, observation_features=measure),
                f.__name__,
                f.__defaults__,
                f.__closure__,
            ),
            mem,
        )

    def predict(observation, horizon=16):
        if p.issued or p.memory.tick:
            return original(observation, horizon)
        limit = p.memory.config.get("color_agreement_px", 0.75)
        wire(False)
        try:
            return original(observation, horizon)
        except ValueError as exc:
            if p.issued or str(exc) not in (
                "Initial source/target detection unavailable",
                "No validated source/target geometry acquired",
            ):
                raise
            p.reset()
            p.memory.config["color_agreement_px"] = limit
            p.vision_state["retry"] = True
            wire(True)
            return original(observation, horizon)

    p.predict = predict
    return p
