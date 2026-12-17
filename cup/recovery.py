"""Recover from repeated transfer lag using the measured home pose."""

import numpy as np
from scipy.spatial.transform import Rotation as R


def rot(q):
    return R.from_quat(np.asarray(q)[[1, 2, 3, 0]])


def quat(r):
    return r.as_quat()[[3, 0, 1, 2]]


def tilt(home, goal, cap):
    d = np.asarray(goal[:3]) - home[:3]
    d[2] = 0
    u = rot(goal[3:7]).as_matrix()[:, 0]
    a = np.cross(u, d)
    if np.linalg.norm(a) < 1e-6 or u[2] > -0.8:
        return np.zeros(3)
    return a / np.linalg.norm(a) * cap


def install(p):
    original = p._continuation
    make = p._make_plan
    p.recovery_events = []

    def recover(state, unfinished=None):
        plan = unfinished if unfinished is not None else p.plan
        b = 8 * p.arm
        idx = slice(b + 3, b + 7)
        original(state, unfinished)
        if plan["stage"] != 2 or p.aborted or len(p.issued) < 32:
            return
        if (
            not np.isfinite(state).all()
            or state[b + 7] >= p.config["gripper"]["closed_threshold"]
        ):
            return
        target = plan["values"][-1].copy()
        nominal = plan.get("neutral_wrist", target[idx].copy())
        tol = p.config["attainment"]["2"]["position_m"]
        gap = np.linalg.norm(target[b : b + 3] - state[b : b + 3])
        lag = np.linalg.norm(p.issued[-1][b : b + 3] - state[b : b + 3])
        prev = plan.get("lagged", False)
        p.plan["lagged"] = bool(lag > tol and gap > tol)
        p.plan["neutral_wrist"] = nominal
        if not (p.plan["lagged"] and prev):
            return
        target[idx] = nominal
        angle = min(np.deg2rad(12), plan.get("angle", 0.0) + np.deg2rad(3))
        rv = tilt(p.recovery_home[b : b + 3], target[b : b + 8], angle)
        if not np.linalg.norm(rv):
            return
        start = rot(state[idx])
        delta = (start.inv() * R.from_rotvec(rv) * rot(nominal)).as_rotvec()
        values = p.plan["values"]
        for row, t in zip(values, np.linspace(0, 1, len(values))):
            row[idx] = quat(start * R.from_rotvec(t * delta))
        p.plan["angle"] = angle
        p.recovery_events.append(
            {
                "n": len(p.issued),
                "gap": float(gap),
                "lag": float(lag),
                "degrees": float(np.degrees(angle)),
            }
        )

    def make_plan(stage, entry, state):
        if not p.issued and stage == 0:
            p.recovery_home = state.copy()
        return make(stage, entry, state)

    p._make_plan = make_plan
    p._continuation = recover
    return p


def enter_transfer(controller, arm, home):
    """Direct grasps bypass approach planning, so preserve its initial pose here."""
    state = np.asarray(home, dtype=float)
    if state.shape != (16,) or not np.isfinite(state).all() or arm not in (0, 1):
        raise ValueError("Expected an arm index and two finite 8-value tool states")
    controller.recovery_home = state.copy()
    controller.arm = arm
    controller.stage = 2
