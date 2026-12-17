"""Robot observations and end-effector motion primitives."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from upstream.scripts import pcp_runtime as rt


def is_episode_end(e):
    return e.done()


def raw16(observation) -> np.ndarray:
    endpose = observation["endpose"]
    state = np.r_[
        np.asarray(endpose["left_endpose"], dtype=float),
        float(endpose["left_gripper"]),
        np.asarray(endpose["right_endpose"], dtype=float),
        float(endpose["right_gripper"]),
    ]
    return rt.prepare_state(state)


def obs(e):
    o = e.get_obs()
    return rt.prepare_image(o["observation"]["head_camera"]["rgb"]), raw16(o)


def move(home, end, N):
    q = home.copy()
    for w in np.linspace(0, 1, N + 1)[1:]:
        for b in (0, 8):
            q[b : b + 3] = (1 - w) * home[b : b + 3] + w * end[b : b + 3]
            q[b + 3 : b + 7] = Slerp(
                [0, 1],
                Rotation.from_quat(
                    np.roll(
                        np.array([home[b + 3 : b + 7], end[b + 3 : b + 7]]), -1, axis=1
                    )
                ),
            )(w).as_quat()[[3, 0, 1, 2]]
        yield q.copy()


def pose(home, y, x):
    q = home.copy()
    for b in [0, 8]:
        q[b : b + 3] = [x if b else -x, y, 1.04]
        q[b + 3 : b + 7] = [0.5, -0.5, 0.5, 0.5]
    return q


def wrists(e):
    o = e.get_obs()
    return [
        o["observation"][key]["rgb"] for key in ["left_camera", "right_camera"]
    ], raw16(o)


def send(e, cmd):
    for a in cmd:
        e.take_action(a, action_type="ee")


def adjust(q, a, xy):
    out = q.copy()
    b = a * 8
    out[b : b + 2] = np.clip(
        xy, [-0.32 if not a else 0.125, -0.21], [-0.125 if not a else 0.32, 0.065]
    )
    return out


def scan(e, K, log):
    _, home = wrists(e)
    prev = home
    for j in range(K["budget"]):
        if j == 0:
            dest = pose(home, K["y"], K["amp"])
            dest[0] += 0.04
            dest[8] += 0.04
        send(e, move(prev, dest, 42 if not j else 20))
        prev = dest
        ims, st = wrists(e)
        views = [detect(im) for im in ims]
        log.append({"st": st.copy(), "views": views})
        seen = [a for a in (0, 1) if views[a]]
        if len(seen) == 1:
            a = seen[0]
            r = views[a]
            b = 8 * a
            if r[3] and np.hypot(r[0] - 160, r[1] - 120) <= (
                K["last"] if j + 1 == K["budget"] else K["tol"]
            ):
                return a, r, st
            center = (
                st[b : b + 2] + K["gain"] * np.array([r[0] - 160, 120 - r[1]]) * 0.00048
            )
            dest = adjust(prev, a, center)
        else:
            dest = pose(home, K["y"] + ((-1) ** j) * K["sweep"], K["amp"])
            dest[0] += 0.04
            dest[8] += 0.04
    return None


def detect(im):
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
    mask = np.uint8((h >= 90) & (h <= 120) & (s >= 55) & (v >= 65))
    n, _l, b, c = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return None
    j = 1 + np.argmax(b[1:, 4])
    x, y, w, d, area = map(int, b[j])
    if area < 600:
        return None
    u, z = c[j]
    circ = cv2.HoughCircles(
        cv2.GaussianBlur(im[:, :, 0], (5, 5), 1.2),
        cv2.HOUGH_GRADIENT,
        1,
        55,
        param1=60,
        param2=20,
        minRadius=75,
        maxRadius=108,
    )
    good = False
    if circ is not None:
        cx, cy, _r = circ[0, 0]
        if np.hypot(cx - u, cy - z) < 78 and area >= 12000:
            u, z = float(cx), float(cy)
            good = True
    if not good:
        if x == 0:
            u = x + w - 92
        if x + w == 320:
            u = x + 92
        if y == 0:
            z = y + d - 92
        if y + d == 240:
            z = y + 92
    return [u, z, area, good]


def vector(a, uv):
    return np.r_[1.0, a, (uv - [160, 120]) / 100]


def project(a, st, uv, w):
    return st + vector(a, uv) @ w


def phi(q):
    x, y = q[:2]
    return [1, x, y, x * y, y * y, float(x > 0), float(x > 0) * y]


def tau(a, t):
    x, y = (np.asarray(t) - [160, 120]) / 100
    return [1, x, y, x * y, y * y, a]


def segment(e, src, dst, n):
    for j, x in enumerate(move(src, dst, n)):
        x[7::8] = src[7::8] + (dst[7::8] - src[7::8]) * (j + 1) / n
        e.take_action(x, action_type="ee")
