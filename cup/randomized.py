"""Multi-view cup and pad localization with a guarded fallback."""

import cv2
import numpy as np

from .clean import dispatch as clean_route
from .controller import ZERO, G, feat, policy, readj
from .motion import (
    adjust,
    detect,
    is_episode_end,
    move,
    obs,
    phi,
    pose,
    project,
    segment,
    send,
    tau,
    wrists,
)
from .recovery import enter_transfer

m = readj(G / "objects.json")
lib = np.load(G / "template.npy", allow_pickle=False)


def rim(im):
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
    out = []
    for width in [15, 25]:
        m = np.uint8((abs(h.astype(float) - 105) <= width) & (s >= 48) & (v > 30))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) < 150 or cv2.contourArea(c) < 10000:
                continue
            valid = c[
                (c[:, 0, 0] > 1)
                & (c[:, 0, 0] < 318)
                & (c[:, 0, 1] > 1)
                & (c[:, 0, 1] < 238)
            ]
            if len(valid) < 185:
                continue
            (x, y), (a, b), ang = cv2.fitEllipse(valid)
            if (
                115 < a < 208
                and a <= b < 218
                and a / b > 0.73
                and 0 < x < 320
                and 0 < y < 240
            ):
                xx, yy = np.mgrid[:240, :320]
                inner = (xx - y) ** 2 + (yy - x) ** 2 < (0.36 * a) ** 2
                fill = m[inner].mean()
                if fill < 0.67:
                    continue
                out.append([x, y, a, b, fill, ang])
    return max(out, key=lambda r: r[4], default=None)


def posefeat(r):
    x, y, a, b = r[:4]
    return [1, 180 / b - 1, 180 / a - 1, (x - 160) / 100, (y - 120) / 100]


def cups(im):
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
    out = []
    for width in [13, 23]:
        m = np.uint8((abs(h.astype(float) - 105) <= width) & (s >= 50) & (v >= 38))
        m[:40] = 0
        _, _, stats, ctr = cv2.connectedComponentsWithStats(m)
        for (x, y, w, b, n), (u, z) in zip(stats[1:], ctr[1:]):
            if not (34 < b < 80 and 6 < w < 80 and n > 140 and (u < 110 or u > 210)):
                continue
            out.append(
                (
                    [float(x), z],
                    [
                        abs(b - (43 + 0.1 * z)) / 10,
                        abs(w / b - 0.86) if x and x + w < 320 else 0.25,
                        abs(n / w / b - 0.79),
                        width / 23,
                    ],
                )
            )
    return out


def pads(im):
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
    out = []
    masks = [
        np.uint8((h >= 12) & (h <= 38) & (s >= 12) & (s <= 75) & (v >= 80) & (v <= 230))
        * 255,
        cv2.Canny(gray, 20, 60),
        cv2.Canny(gray, 9, 32),
    ]
    for k, m in enumerate(masks):
        for c in cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) < 45 or cv2.contourArea(c) < 650:
                continue
            (x, y), (a, b), _theta = cv2.fitEllipse(c)
            if not (78 < x < 242 and 82 < y < 225 and 29 < a < 67 and 39 < b < 73):
                continue
            u, z = map(int, (x, y))
            p = np.s_[z - 12 : z + 13, u - 12 : u + 13]
            r, g, blue = np.median(im[p], axis=(0, 1))
            out.append(
                (
                    [x, y],
                    [
                        abs(b - (36 + 0.114 * y)) / 5 + abs(a - (20 + 0.17 * y)) / 6,
                        abs(cv2.contourArea(c) / (a * b * 0.785) - 1) * 10,
                        abs((r - blue) / (g + 1) - 0.12) * 4
                        + abs((r - g) / (g + 1) - 0.03) * 3,
                        abs(gray[p].std() - 10) / 12,
                        k / 2,
                    ],
                )
            )
    return out


def pick(c, k):
    if not c:
        return None
    return min(c, key=lambda e: np.dot(e[1], k))[0]


def norm(im):
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("float32")
    return g - cv2.GaussianBlur(g, (0, 0), 2)


def localize(im, lib):
    g = norm(im)
    best = (-1, None)
    for w in range(44, 65, 2):
        for ratio in (0.8, 0.89, 0.96):
            h = int(w * ratio)
            t = cv2.resize(lib, (w, h))
            _, score, _, (x, y) = cv2.minMaxLoc(
                cv2.matchTemplate(g[53:235, 52:266], t, cv2.TM_CCOEFF_NORMED)
            )
            if score > best[0]:
                best = (score, [52 + x + w / 2, 53 + y + h / 2])
    return best


def headread(im):
    c = pick(cups(im), m["0"])
    p = pick(pads(im), m["1"])
    sc, pt = localize(im, lib)
    if sc > 0.38 and (p is None or np.linalg.norm(np.subtract(pt, p)) > 5):
        p = pt
    return c, p, sc, pt


def sight(e, home, a, goal):
    q = pose(home, -0.15, 0.225)
    8 * a
    # view the pad from right camera, whose centre is near the flange
    q[8:10] = np.clip(goal, [0.015, -0.2], [0.18, 0.06])
    segment(e, home, q, 48)
    ims, s = wrists(e)
    return ims[1], s, q


def circle(im):
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    c = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (7, 7), 1.8),
        cv2.HOUGH_GRADIENT,
        1,
        70,
        param1=50,
        param2=26,
        minRadius=62,
        maxRadius=90,
    )
    if c is None:
        return None
    choices = []
    for x, y, r in c[0]:
        if x < 18 or y < 16:
            continue
        u, v = int(x), int(y)
        patch = im[v - 14 : v + 14, u - 14 : u + 14]
        if not patch.size:
            continue
        mean = np.mean(patch, axis=(0, 1))
        choices.append(
            (
                abs(r - 77)
                + max(0, mean[2] - mean[0])
                + 0.1 * np.linalg.norm([x - 120, y - 80]),
                [float(x), float(y), float(r)],
            )
        )
    return min(choices)[1] if choices else None


def vec(c, a):
    return np.array([1, a, (c[0] - 120) / 100, (c[1] - 80) / 100])


def observe_cup(e, home, m, rec, hint):
    K = m["K"]
    prev = home
    for j in range(K["budget"] + 1):
        if not j:
            dest = pose(home, K["y"], K["amp"])
            dest[0] += 0.04
            dest[8] += 0.04
        send(e, move(prev, dest, 42 if not j else 20))
        prev = dest
        ims, st = wrists(e)
        opts = []
        for a, im in enumerate(ims):
            h = detect(im)
            r = rim(im)
            if not h and not r:
                continue
            if r and (
                not h or not h[3] or np.linalg.norm(np.subtract(h[:2], r[:2])) > 36
            ):
                h = r[:2] + [0, True]
            u = np.linalg.norm(np.subtract(h[:2], [160, 120]))
            score = (
                3 * float(h[3])
                + 2 * float(r is not None)
                + float(hint == a)
                - min(u / 150, 1)
            )
            opts.append((score, a, h, r))
        opts.sort(reverse=True)
        rec["trace"].append({"opts": opts, "st": st})
        if opts and (len(opts) == 1 or opts[0][0] - opts[1][0] > 0.15):
            _, a, h, r = opts[0]
            b = 8 * a
            close = np.linalg.norm(np.subtract(h[:2], [160, 120])) <= (
                K["last"] if j + 1 >= K["budget"] else K["tol"]
            )
            xy = project(a, st[b : b + 2], np.array(h[:2]), m["W"])
            if h[3] and close and (abs(xy[0]) < 0.337 or j + 1 > K["budget"]):
                dz = 0.0
                if r:
                    z, dx, dy = np.array(posefeat(r) + [a]) @ np.array(
                        readj(G / "geometry.json")
                    )
                    dz = float(np.clip(st[b + 2] - 1.04 - z, -0.03, 0.03))
                    if abs(dz) < 0.003:
                        dz = 0.0
                    point = st[b : b + 2] + [dx, dy]
                    weight, limit = readj(G / "fusion.json")["winner"]
                    if np.linalg.norm(point - xy) < limit:
                        xy = weight * point + (1 - weight) * xy
                if not (
                    0.12 < abs(xy[0]) < 0.350
                    and -0.23 < xy[1] < 0.08
                    and np.linalg.norm(xy - st[b : b + 2]) < 0.125
                ):
                    return "reach"
                rec.update(arm=a, xy=xy, dz=dz)
                return a, xy, st
            dest = adjust(
                prev,
                a,
                st[b : b + 2]
                + K["gain"] * np.array([h[0] - 160, 120 - h[1]]) * 0.00048,
            )
        else:
            dest = pose(home, K["y"] + ((-1) ** j) * K["sweep"], K["amp"])
            dest[0] += 0.04
            dest[8] += 0.04
    return "unresolved"


def grasp(e, m, rec, result, head, home):
    a, xy, st = result
    b = 8 * a
    q = st.copy()
    q[b : b + 2] = xy
    q[b + 7] = 0.60
    q[b + 3 : b + 7] = [0.5, -0.5, 0.5, 0.5]
    q[b + 2] = 1.036
    # clear the idle wrist before transport
    other = 8 - b
    q[other : other + 8] = home[other : other + 8]
    segment(e, st, q, 38)
    down = q.copy()
    down[b + 2] = m["height"] + rec["dz"]
    segment(e, q, down, 22)
    shut = down.copy()
    shut[b + 7] = 0.0
    segment(e, down, shut, 23)
    im, st = obs(e)
    rec["closed"] = st
    p = policy()
    p.v = ZERO
    pc = p.p
    enter_transfer(pc, a, home)
    pc.memory.update(head, home, 0)
    target = {
        "xy": np.array(rec["pad"]),
        "control_xy": np.array(rec["pad"]),
        "valid": True,
        "age": 0,
        "confidence": 1.0,
        "source": "fusion",
    }
    pc.memory.records["target"] = target
    pc.memory.target_reference_status = "validated"
    pc.memory.initial_area["target"] = pc.memory.initial_area.get("target", 1600)
    pc.memory.source_anchor = np.array(phi(xy)) @ m["matrix"]
    original = pc._make_plan

    def corrected(stage, entry, causal):
        plan = original(stage, entry, causal)
        if stage in (2, 3):
            vals = plan["values"][:, b : b + 2]
            goal = rec["goal"]
            delta = goal - vals[-1]
            rec["delta"] = delta
            if np.linalg.norm(delta) <= 0.09:
                vals += np.linspace(0, 1, len(vals))[:, None] * delta
            if stage == 3:
                vals[:] = entry[b : b + 2]
            z = plan["values"][:, b + 2]
            z += np.linspace(0, 1, len(z)) * rec["dz"]
        return plan

    pc._make_plan = corrected
    pc.plan = pc._make_plan(2, st, st)
    pc.cursor = 0
    origin = feat(head)["vessel"].get("xy")
    while not is_episode_end(e):
        im, st = obs(e)
        rec["transfer"].append([e.take_action_cnt, st, feat(im)["vessel"].get("xy")])
        if (
            origin is not None
            and rec["transfer"][-1][2] is not None
            and st[b + 2] - down[b + 2] > 0.045
            and st[b + 7] < 0.2
        ) and (
            np.linalg.norm(np.subtract(rec["transfer"][-1][2], origin))
            < readj(G / "trigger.json")["still"]
        ):
            rec["possible_miss"] = True
            if len(rec["transfer"]) >= 3 and all(
                x[2] is not None
                and np.linalg.norm(np.subtract(x[2], origin))
                < readj(G / "trigger.json")["still"]
                for x in rec["transfer"][-2:]
            ):
                return "unverified_lift"
        progress = e.take_action_cnt
        for cmd in p.batch(im, st):
            e.take_action(cmd, action_type="ee")
            if is_episode_end(e):
                break
        if e.take_action_cnt <= progress and not is_episode_end(e):
            raise RuntimeError("No action progress")
    return "finished"


def wrist_route(e, rec):
    head, home = obs(e)
    m = readj(G / "wrist.json")
    c, t, score, pt = headread(head)
    rec.update(cup=c, pad=t, template=score, template_xy=pt)
    hint = None if c is None else int(c[0] >= 160)
    if t is None and score < 0.23:
        return "no_pad"
    if t is None:
        t = pt
    goal = tau(1, t) @ np.array(m["release"])
    view, s, _q = sight(e, home, 1, goal)
    w = circle(view)
    rec["pad_wrist"] = w
    fresh, _ = obs(e)
    _c2, t2, score2, pt2 = headread(fresh)
    rec["pad_second"] = [t2, score2, pt2]
    if score2 > score and score2 > 0.38:
        t = pt2
    if (
        w is None
        and score < 0.32
        and score2 < 0.32
        and (t2 is None or np.linalg.norm(np.subtract(t, t2)) > 4)
    ):
        return "unconfirmed_pad"
    rec["pad"] = t
    result = observe_cup(e, s, m, rec, hint)
    if isinstance(result, str):
        return result
    a = result[0]
    g = tau(a, t) @ np.array(m["release"])
    if w is not None:
        wp = s[8:10] + vec(w, a) @ np.array(readj(G / "pad.json"))
        rec["pad_estimate"] = wp
        if np.linalg.norm(wp - g) < 0.04:
            g = 0.5 * (wp + g)
    rec["goal"] = g
    return grasp(e, m, rec, result, head, home)


def dispatch(e, rec):
    im, _h = obs(e)
    raw = feat(im)
    t = raw["target"]
    c = raw["vessel"]
    # preserve old control when the original and independent measurements agree
    if (
        t["valid"]
        and c["valid"]
        and t.get("shape_supported")
        and (
            t.get("color_agreement_px") is not None and t["color_agreement_px"] <= 0.75
        )
    ):
        v, _p, sc, pt = headread(im)
        if (
            sc > 0.5
            and v
            and np.linalg.norm(np.subtract(v, c["control_xy"])) <= 4
            and np.linalg.norm(np.subtract(pt, t["xy"])) <= 4
        ):
            rec["route"] = "retained"
            return clean_route(e, rec)
    rec["route"] = "active"
    return wrist_route(e, rec)
