"""Select compatible records and abstain on ambiguity."""

from copy import deepcopy

import numpy as np

DEFAULT = (0.75, 0.75, 20)
ZERO = list(DEFAULT) + [0] * 6


def phi(x):
    a, b = np.asarray(x, float).reshape(2, 2)
    return np.r_[b - a, (a + b) / 2]


def dist(x, y):
    return float(np.linalg.norm(phi(x) - phi(y)))


def features(raw):
    try:
        a = np.asarray([*raw["vessel"]["xy"], *raw["target"]["xy"]], float)
        if a.shape == (4,) and np.isfinite(a).all():
            return a
    except (KeyError, TypeError, ValueError):
        pass
    return None


def match(records, version, scope, x):
    if x is None or len(x) != 4 or not np.isfinite(x).all():
        return None
    hits = [
        r["params"]
        for r in records
        if r["version"] == version
        and r["scope"] == scope
        and np.all(np.asarray(r["lo"]) <= x)
        and np.all(np.asarray(r["hi"]) >= x)
        and (r.get("cut") is None or (x[r["cut"][0]] > r["cut"][1]) == r["side"])
    ]
    return hits[0] if len(hits) == 1 else None


def valid(v):
    return (
        len(v) == 9
        and np.isfinite(v).all()
        and 0.55 <= v[0] <= 0.85
        and 0.25 <= v[1] <= 1.5
        and 10 <= v[2] <= 40
        and int(v[2]) == v[2]
        and max(map(abs, v[3:])) <= 1
        and (tuple(v[:3]) == DEFAULT or not any(v[3:]))
    )


def route(records, version, raw, cut):
    default = list(DEFAULT) + [0] * 6
    t = raw["target"]
    v = raw["vessel"]
    ok = (
        t.get("valid")
        and v.get("valid")
        and t.get("shape_supported")
        and t.get("color_agreement_px") is not None
        and t["color_agreement_px"] <= 0.75
    )
    scope = "arm" + str(int(v["control_xy"][0] >= cut)) if ok else "vision"
    x = features(raw)
    if x is None:
        return default
    p = match(records, version, scope, x)
    if (
        p is None
        or not valid(p)
        or (ok and tuple(p[:3]) != DEFAULT)
        or (not ok and any(p[3:]))
    ):
        return default
    return p


def transport(policy, enabled=False):
    ex = policy.config["execution"]
    if ex["issued_budget_by_stage"]["2"] != 138:
        raise ValueError("unexpected PCP budget")
    if enabled:
        policy.config["execution"] = deepcopy(ex)
        policy.config["execution"]["issued_budget_by_stage"]["2"] = 500
    return policy


def decision(x, rule):
    if x is None or np.shape(x) != (4,) or not np.isfinite(x).all():
        return "missing"
    pos = sorted(dist(x, y) for y in rule["safe"])
    neg = min((dist(x, y) for y in rule["negative"]), default=np.inf)
    g = min((dist(x, y) for y in rule["gains"]), default=np.inf)
    if len(pos) < 2 or not np.isfinite(rule["radius"]) or rule["radius"] <= 0:
        return "unsupported"
    limit = max(pos[1], g)
    if limit >= neg:
        return "conflict"
    return "reuse" if limit <= rule["radius"] else "distant"


def choose(book, version, raw, cut, rules, legacy, features, valid, zero):
    try:
        if not np.isfinite(cut):
            return zero
        t = raw["target"]
        v = raw["vessel"]
        x = features(raw)
        if x is None:
            return zero
        if not (
            t["valid"]
            and v["valid"]
            and t["shape_supported"]
            and t.get("color_agreement_px") is not None
            and t["color_agreement_px"] <= 0.75
        ):
            return legacy(book, version, raw, cut)
        if not np.isfinite(v["control_xy"]).all():
            return zero
        k = "arm" + str(int(v["control_xy"][0] >= cut))
        es = [m for m in book if m["scope"] == k and m["version"] == version]
        rs = [r for r in rules if r["scope"] == k and r["version"] == version]
        if len(es) != 1 or len(rs) != 1:
            return zero
        p = es[0]["params"]
        if not valid(p) or p != rs[0]["params"] or p[:3] != zero[:3]:
            return zero
        if legacy(book, version, raw, cut) == p:
            return p
        return p if decision(x, rs[0]) == "reuse" else zero
    except (TypeError, IndexError, KeyError, ValueError):
        return zero


def bind(
    base, route, features, valid, zero, rules, cut, *, relational=False, extended=False
):
    # Resolve the applicable experience before the first action batch.
    class Variant(base):
        def __init__(self, book, version):
            super().__init__(book, version)
            transport(self.p, extended)

        def batch(self, im, st):
            if relational and self.v is None:
                raw = base.batch.__globals__["feat"](im)
                if self.p.config["arm_split_x"] != cut:
                    raise ValueError("split mismatch")
                p = choose(
                    self.book,
                    self.version,
                    raw,
                    cut,
                    rules,
                    route,
                    features,
                    valid,
                    zero,
                )
                if p[:3] == zero[:3]:
                    self.v = p
                elif p != route(self.book, self.version, raw, cut):
                    raise ValueError("vision mismatch")
            yield from super().batch(im, st)

    return Variant
