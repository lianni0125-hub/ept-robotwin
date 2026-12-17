"""Bind learned experience to a fresh upstream controller."""

import json
from pathlib import Path

import cv2
import numpy as np

from upstream.scripts import pcp_runtime as rt

from . import vision
from .recovery import install
from .routing import DEFAULT, ZERO, bind, features, route, valid

B = Path(rt.__file__).resolve().parents[1] / "robotwin/place_empty_cup/policy"
G = Path(__file__).resolve().parent / "data"


def readj(f):
    return json.loads(f.read_text(encoding="utf8"))


def load_controller():
    """Detach fitted arrays from the upstream NPZ file before returning."""
    instance, manifest = rt.load_bundle(B)
    with instance.data as archive:
        instance.data = {key: archive[key] for key in archive.files}
    return instance, manifest


P, _ = load_controller()
feat = type(P).predict.__globals__["observation_features"]


# Adapted from Hanxiao Jiang, Pixel Code Policy (MIT, see upstream/LICENSE).
def features_with_thresholds(rgb, area_limit, shape_limit):
    """HSV connected components chosen by cross-demonstration geometry comparison.
    Vessel control coordinates are left silhouette edge and centroid y; this
    remains usable under demonstrated right-image clipping. Centroids remain
    separate visual outcome coordinates.
    """
    hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
    H, S, V = cv2.split(hsv)
    lab = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2LAB)
    yy = np.arange(rgb.shape[0])[:, None]
    roi = (yy >= 40) & (yy < rgb.shape[0] - 10)
    masks = [
        (H >= 92) & (H <= 118) & (S >= 55) & (V >= 65) & roi,
        (H >= 12) & (H <= 38) & (S >= 12) & (S <= 75) & (V >= 80) & (V <= 230) & roi,
    ]
    out = {}
    for name, mask in zip(("vessel", "target"), masks):
        n, _labels, stats, centroids = cv2.connectedComponentsWithStats(
            np.uint8(mask), 8
        )
        if n <= 1:
            out[name] = {"valid": False, "xy": None, "confidence": 0.0, "area": 0.0}
            continue
        j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = stats[j]
        if area < area_limit:
            out[name] = {
                "valid": False,
                "xy": None,
                "confidence": 0.0,
                "area": float(area),
            }
            continue
        cx, cy = centroids[j]
        clipped = bool(x == 0 or x + w == rgb.shape[1])
        out[name] = {
            "valid": True,
            "xy": np.array([cx, cy], float),
            "control_xy": np.array([x, cy], float)
            if name == "vessel"
            else np.array([cx, cy], float),
            "confidence": 0.7 if clipped else 1.0,
            "area": float(area),
            "box": [int(x), int(y), int(w), int(h)],
            "clipped": clipped,
        }
    lm = np.uint8(
        (lab[:, :, 2] >= 132)
        & (lab[:, :, 0] >= 80)
        & (lab[:, :, 0] <= 230)
        & (lab[:, :, 1] <= 134)
        & roi
    )
    ln, _, ls, lc = cv2.connectedComponentsWithStats(lm, 8)
    agreement = None
    if ln > 1 and out["target"]["valid"]:
        lj = 1 + int(np.argmax(ls[1:, cv2.CC_STAT_AREA]))
        agreement = float(np.linalg.norm(lc[lj] - out["target"]["xy"]))
    out["target"]["color_agreement_px"] = agreement
    if out["target"]["valid"]:
        targetmask = np.uint8(masks[1])
        _nn, ll, ss, _cc = cv2.connectedComponentsWithStats(targetmask, 8)
        jj = 1 + int(np.argmax(ss[1:, 4]))
        contours, _ = cv2.findContours(
            np.uint8(ll == jj), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        c = max(contours, key=cv2.contourArea)
        circ = 4 * np.pi * cv2.contourArea(c) / max(cv2.arcLength(c, True) ** 2, 1.0)
        out["target"]["circularity"] = float(circ)
        out["target"]["shape_supported"] = bool(circ >= shape_limit)
    return out


def expose(p, vec):
    a, b, c = vec
    if not valid([*vec] + [0] * 6):
        raise ValueError("Invalid vision parameters")
    type(p).predict.__globals__["observation_features"] = lambda rgb: (
        features_with_thresholds(rgb, c, a)
    )
    p.memory.config["color_agreement_px"] = b


def command(p, a, x):
    if len(x) != 6 or not np.isfinite(x).all() or max(map(abs, x)) > 1:
        raise ValueError("Invalid action offsets")
    item = p.pending[0] if p.pending else None
    cmd = a.copy()
    stage = -1 if not item else item[0]["stage"]
    if item and not p.aborted and not p.completed and any(x):
        b = 8 * p.arm
        d = np.asarray(x) * [0.012, 0.006, 0.018, 0.010, 0.010, 0.008]
        if stage in (0, 1, 2):
            cmd[b + 2] += d[stage]
        if stage == 2:
            plan, index = item
            cmd[b : b + 3] += d[3:] * (index / (len(plan["values"]) - 1))
        if stage == 3:
            cmd[b : b + 3] += d[3:]
    return rt.check_actions(cmd[None], horizon=1)[0], stage


class Policy:
    def __init__(self, book, version):
        self.p, self.m = load_controller()
        self.p.reset()
        self.book = book
        self.version = version
        self.v = None
        self.n = 0

    def batch(self, im, st):
        if self.v is None:
            self.v = route(self.book, self.version, feat(im), P.config["arm_split_x"])
            if tuple(self.v[:3]) != DEFAULT:
                expose(self.p, self.v[:3])
        pack = rt.make_observation(
            self.m,
            im,
            st,
            first=self.n == 0,
            action_index=self.n,
            timestamp=self.n / 30.0,
        )
        for a in rt.check_actions(self.p.predict(pack, horizon=16), horizon=16):
            cmd, _ = command(self.p, a, self.v[3:])
            self.p.on_action_issued(cmd.copy())
            self.n += 1
            yield cmd


memory = readj(G / "memory.json")
rules = readj(G / "support.json")["rules"]
perception = readj(G / "perception.json")


def policy():
    adapter = bind(
        Policy,
        route,
        features,
        valid,
        ZERO,
        rules,
        P.config["arm_split_x"],
        relational=True,
        extended=True,
    )
    p = adapter(memory["book"], memory["base_version"])
    install(p.p)
    vision.attach(p.p, perception["winner"], perception["cal"])
    return p
