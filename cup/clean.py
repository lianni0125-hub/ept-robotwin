"""Conditional experience routing and wrist fallback."""

import numpy as np

from . import vision
from .controller import ZERO, G, feat, perception, policy, readj
from .motion import (
    adjust,
    detect,
    is_episode_end,
    move,
    obs,
    phi,
    project,
    scan,
    segment,
    send,
    tau,
    wrists,
)
from .recovery import enter_transfer


def edge(v):
    if not v.get("box"):
        return None
    x, _y, w, h = v["box"]
    gap = min(x, 320 - x - w)
    if gap <= 0 or min(w, h) <= 0:
        return None  # keep PCP's clipped-view compensation
    return gap / h, w / h


def pre(v, m):
    z = edge(v)
    return bool(z and z[0] < m["margin"] and z[1] < m["aspect"])


def post(st, b, low, xy, origin, m):
    return bool(
        xy is not None
        and origin is not None
        and low is not None
        and st[b + 2] - low >= m["lift"]
        and np.linalg.norm(np.subtract(xy, origin)) <= m["still"]
    )


def active(e, m, record):
    result = scan(e, m["K"], record["trace"])
    if result is None:
        return "unresolved"
    a, r, st = result
    b = 8 * a
    xy = project(a, st[b : b + 2], np.array(r[:2]), m["W"])
    if abs(xy[0]) >= 0.337:
        dest = adjust(
            st,
            a,
            st[b : b + 2]
            + m["K"]["gain"] * np.array([r[0] - 160, 120 - r[1]]) * 0.00048,
        )
        send(e, move(st, dest, 20))
        ims, st = wrists(e)
        views = [detect(im) for im in ims]
        record["trace"].append({"st": st.copy(), "views": views})
        r = views[a]
        if (
            not r
            or not r[3]
            or np.linalg.norm(np.array(r[:2]) - [160, 120]) > m["K"]["last"]
        ):
            return "unresolved"
        xy = project(a, st[b : b + 2], np.array(r[:2]), m["W"])
    record.update(arm=a, xy=xy)
    if not (
        0.12 < abs(xy[0]) < 0.350
        and -0.23 < xy[1] < 0.08
        and np.linalg.norm(xy - st[b : b + 2]) < 0.125
    ):
        return "reach"
    return a, xy, st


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
    down[b + 2] = m["height"]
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
    target = pc.memory.records.get("target")
    if target is None:
        return "no_target"
    if not target["valid"]:
        opts = vision.rank(head, "target", perception["winner"][:3])
        td = pc.memory.last_raw["target"]
        if (
            not opts
            or opts[0]["confidence"] < perception["winner"][2]
            or td.get("color_agreement_px") is None
            or td["color_agreement_px"] > 0.75
            or np.linalg.norm(opts[0]["xy"] - td["xy"]) > 3
        ):
            return "uncertain_target"
        target["valid"] = True
        pc.memory.target_reference_status = "validated"
    pc.memory.source_anchor = np.array(phi(xy)) @ m["matrix"]
    original = pc._make_plan

    def corrected(stage, entry, causal):
        plan = original(stage, entry, causal)
        if stage in (2, 3):
            vals = plan["values"][:, b : b + 2]
            goal = tau(a, target["xy"]) @ np.array(m["release"])
            delta = goal - vals[-1]
            rec["delta"] = delta
            if np.linalg.norm(delta) <= 0.09:
                vals += np.linspace(0, 1, len(vals))[:, None] * delta
            if stage == 3:
                rec["release_delta"] = delta
                vals[:] = entry[b : b + 2]
        return plan

    pc._make_plan = corrected
    pc.plan = pc._make_plan(2, st, st)
    pc.cursor = 0
    while not is_episode_end(e):
        im, st = obs(e)
        rec.setdefault("pc", []).append([pc.stage, pc.aborted, pc.cursor])
        rec["transfer"].append([e.take_action_cnt, st, feat(im)["vessel"].get("xy")])
        progress = e.take_action_cnt
        for cmd in p.batch(im, st):
            e.take_action(cmd, action_type="ee")
            if is_episode_end(e):
                break
        if e.take_action_cnt <= progress and not is_episode_end(e):
            raise RuntimeError("No action progress")
    return "finished"


def dispatch(e, rec, observe=obs, send_cmd=None):
    m = readj(G / "trigger.json")
    model = readj(G / "wrist.json")
    head, home = observe(e)
    v = feat(head)["vessel"]
    origin = v.get("xy")
    p = policy()
    im, st = head, home
    low = None
    reason = "pre" if pre(v, m) else None
    while not reason and not is_episode_end(e):
        if p.p.arm is not None:
            b = 8 * p.p.arm
            if (
                p.p.stage == 0
                and p.p.aborted
                and st[b + 7] > 0.4
                and origin is not None
            ):
                cur = feat(im)["vessel"].get("xy")
                if (
                    cur is not None
                    and np.linalg.norm(np.subtract(cur, origin)) <= m["still"]
                ):
                    reason = "approach_abort"
                    break
            if p.p.stage >= 1:
                low = min(low or 10, st[b + 2])
            rec.setdefault("monitor", []).append(
                [
                    e.take_action_cnt,
                    p.p.stage,
                    st[b + 2],
                    st[b + 7],
                    low,
                    feat(im)["vessel"].get("xy"),
                ]
            )
            if post(st, b, low, feat(im)["vessel"].get("xy"), origin, m):
                reason = "post"
                break
        try:
            cmd = None
            for cmd in p.batch(im, st):
                if send_cmd:
                    send_cmd(e, cmd)
                else:
                    e.take_action(cmd, action_type="ee")
                if is_episode_end(e):
                    break
            if cmd is None:
                raise RuntimeError("Empty action batch")
        except ValueError as err:
            if e.take_action_cnt or str(err) not in (
                "Initial source/target detection unavailable",
                "No validated source/target geometry acquired",
            ):
                raise
            reason = "missing"
            break
        if not is_episode_end(e):
            im, st = obs(e)
            if p.p.arm is not None:
                b = 8 * p.p.arm
                if cmd[b + 7] < 0.1 and st[b + 7] > 0.85 and p.p.stage >= 1:
                    reason = "closure_fault"
                    break
    rec["reason"] = reason
    rec["at"] = e.take_action_cnt
    if not reason:
        return "normal"
    if e.take_action_cnt + 300 > 500:
        return "budget"
    if reason in ("post", "closure_fault", "approach_abort"):
        # Withdraw from the old plan and restore the original open observation pose.
        raised = st.copy()
        raised[b + 2] = max(1.04, st[b + 2])
        segment(e, st, raised, 10)
        segment(e, raised, home, 36)
    result = active(e, model, rec)
    if isinstance(result, str):
        return result
    return grasp(e, model, rec, result, head, home)
