"""Learning components. Callers supply paired, training-only observations."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .routing import DEFAULT, dist, features, match, valid
from .vision import checked


@dataclass(frozen=True)
class Outcome:
    ok: object
    quality: tuple
    hit: bool = True
    unsafe: bool = False


def compare(b, i, c):
    if not len(b) == len(i) == len(c) or not b:
        raise ValueError("incomplete panel")
    if any(t.unsafe for t in c):
        return "pause"
    for t in [*b, *i, *c]:
        if t.ok is None or len(t.quality) != 2 or not np.isfinite(t.quality).all():
            return "unknown"
    for a, y, z in zip(b, i, c):
        for old in (a, y):
            if old.ok and (not z.ok or max(np.subtract(z.quality, old.quality)) > 1):
                return "veto"
        if z.ok and not y.ok and not z.hit:
            return "unknown"
    if any(z.ok and not y.ok for y, z in zip(i, c)):
        return "gain"
    q = [np.mean(np.subtract(y.quality, z.quality)) for y, z in zip(i, c) if y.ok]
    return "quality" if q and np.median(q) > 1 else "flat"


class Search:
    def __init__(self, b, anchor):
        self.b = self.i = b
        self.x = np.asarray(anchor, float)
        self.seen = [self.x]
        self.hist = []
        self.flat = []
        self.end = None
        self.nominate = False

    def observe(self, x, c, budget=False):
        if self.end:
            raise RuntimeError("stopped")
        x = np.asarray(x, float)
        if x.shape != self.x.shape or not np.isfinite(x).all() or np.any(abs(x) > 1):
            raise ValueError()
        if any(np.allclose(x, y) for y in self.seen):
            self.end = "repeat"
            return
        self.seen.append(x)
        r = compare(self.b, self.i, c)
        if r in ("gain", "quality"):
            self.i = c
            self.x = x
            self.flat = []
        else:
            self.flat.append(x if r == "flat" else None)
        gain = sum(bool(z.ok and not t.ok and z.hit) for z, t in zip(self.i, self.b))
        dirs = [v - self.x for v in self.flat[-3:] if v is not None]
        wide = any(
            a @ b <= 0.5 * np.linalg.norm(a) * np.linalg.norm(b)
            for a in dirs
            for b in dirs
        )
        cap = budget or len(self.seen) >= 13
        if r in ("pause", "unknown"):
            self.end = r
        elif gain >= 2 and all(z.ok for z in self.i):
            self.end = "covered"
        elif len(self.seen) >= 5 and len(self.flat) >= 3 and wide:
            self.end = "plateau"
        elif cap:
            self.end = "budget"
        self.nominate = self.end in ("covered", "plateau") and gain >= 2
        self.hist.append((x.tolist(), r, gain, self.end, cap, self.x.tolist()))


def split(X, Y):
    # Y = paired admissible successes [start, proposal], col0 is default
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    if (
        X.ndim != 2
        or X.shape[1] != 4
        or Y.ndim != 2
        or len(X) != len(Y)
        or len(X) < 6
        or not np.isfinite(X).all()
        or not np.isin(Y, [0, 1]).all()
    ):
        return None

    def fit(x, y):
        totals = y.sum(0)
        shared = int(totals.argmax())
        best = totals[shared]
        rule = None
        for j in range(4):
            u = np.unique(x[:, j])
            for t in (u[1:] + u[:-1]) / 2:
                m = x[:, j] <= t
                if min(m.sum(), (~m).sum()) < 2:
                    continue
                a, b = y[m].sum(0), y[~m].sum(0)
                if a.max() + b.max() > best:
                    rule = (j, float(t), int(a.argmax()), int(b.argmax()))
                    best = a.max() + b.max()
        return shared, rule

    _, rule = fit(X, Y)
    if not rule:
        return None
    diff = []
    for k in range(len(X)):
        m = np.arange(len(X)) != k
        a, r = fit(X[m], Y[m])
        h = a if r is None else r[2 + int(X[k, r[0]] > r[1])]
        diff.append(Y[k, h] - Y[k, a])
        if Y[k, h] < Y[k, 0]:
            return None
    if min(diff) < 0 or sum(diff) < 2:
        return None
    for side in (0, 1):
        m = (X[:, rule[0]] > rule[1]) == side
        h = rule[2 + side]
        if h and ((Y[m, h] - Y[m, 0]).sum() < 2 or (Y[m, h] < Y[m, 0]).any()):
            return None
    return rule


def vector(k):
    return np.array(checked(k)) / [26, 1, 1, 1]


def pool():
    return list(product((12, 18, 24), (0.25, 0.5, 0.75), (0.6, 0.75), (0.0, 0.5, 1.0)))


def solve(base, screen, execute, remaining, log, options=None):
    if not base or any(x.unsafe or x.ok is None for x in base):
        return None
    if sum(not x.ok for x in base) < 2:
        log.append({"stop": "insufficient"})
        return None
    s = Search(base, np.zeros(4))
    pending = {}
    best = None
    for k in options if options is not None else pool():
        k = checked(k)
        cover, safe = screen(k)
        if len(cover) != len(base):
            raise ValueError("panel")
        if safe and any(cover):
            pending[k] = np.asarray(cover, bool)
    while pending and not s.end:
        if remaining() < len(base):
            log.append({"stop": "budget"})
            return None

        def score(k):
            x = vector(k)
            loss = np.array([not v.ok for v in s.i])
            sim = np.array([np.exp(-5 * np.sum((x - h[0]) ** 2)) for h in s.hist])
            sign = np.array(
                [
                    {"veto": -2, "flat": -1, "gain": 1, "quality": 0.5}.get(h[1], 0)
                    for h in s.hist
                ]
            )
            return (
                np.sum(pending[k] & loss) / max(1, loss.sum())
                + float(sim @ sign) / (1 + sim.sum()),
                -np.linalg.norm(x),
            )

        k = max(pending, key=score)
        prior = score(k)[0]
        del pending[k]
        rows = execute(k)
        if len(rows) != len(base) or not all(isinstance(t, Outcome) for t in rows):
            raise ValueError("outcomes")
        s.observe(vector(k), rows)
        status = s.hist[-1][1]
        if status in ("gain", "quality"):
            best = k
        log.append({"k": k, "score": prior, "status": status, "stop": s.end})
    if not s.end:
        log.append({"stop": "exhausted"})
    return best if s.nominate else None


def draft(scope, version, X, Y, params):
    X = np.asarray(X)
    Y = np.asarray(Y)
    if scope not in ("arm0", "arm1") or len(params) != Y.shape[1] or len(X) != len(Y):
        raise ValueError()
    if not np.isfinite(X).all() or not np.isin(Y, [0, 1]).all():
        return []
    rule = split(X, Y)
    if rule:
        choices = [(side, rule[2 + side]) for side in [0, 1]]
    else:
        choices = [(0, int(Y.sum(0).argmax()))]
    out = []
    for side, h in choices:
        if h == 0:
            continue
        m = np.ones(len(X), bool) if not rule else ((X[:, rule[0]] > rule[1]) == side)
        if (
            (Y[m, h] < Y[m, 0]).any()
            or (Y[m, h] - Y[m, 0]).sum() < 2
            or not valid(params[h])
        ):
            return []
        out.append(
            {
                "id": scope + "-" + str(side),
                "scope": scope,
                "version": version,
                "lo": X.min(0).tolist(),
                "hi": X.max(0).tolist(),
                "params": params[h],
                "cut": rule,
                "side": side,
            }
        )
    return out


def support(entry, points, states):
    if len(points) != len(states) or entry["scope"] not in ("arm0", "arm1"):
        raise ValueError()
    grouped = {}
    for x, s in zip(points, states):
        if np.shape(x) != (4,) or not np.isfinite(x).all():
            raise ValueError()
        grouped.setdefault(tuple(map(float, x)), set()).add(s)
    good = []
    negative = []
    gain = []
    for x, labels in sorted(grouped.items()):
        if not labels <= {"gain", "keep"}:
            negative.append(x)
            continue
        good.append(x)
        if labels == {"gain"}:
            gain.append(x)
    r = (
        float(np.median([sorted(dist(x, y) for y in good if y != x)[1] for x in good]))
        if len(good) >= 3
        else 0.0
    )
    return {
        "scope": entry["scope"],
        "version": entry["version"],
        "params": entry["params"],
        "safe": good,
        "gains": gain,
        "negative": negative,
        "radius": r,
    }


class Panel:
    def __init__(self, scope, starts, b):
        if (
            scope not in ("arm0", "arm1")
            or not 2 <= sum(t.ok for t in b) <= 4
            or not 2 <= sum(not t.ok for t in b) <= 4
        ):
            raise ValueError("support")
        if len(starts) != len(b) or len(set(starts)) != len(b):
            raise ValueError("pairs")
        self.s = Search(b, [0] * 6)
        self.starts = tuple(starts)
        self.h = []
        self.pending = None
        self.scope = scope

    def ask(self, balance):
        if self.s.end or self.pending is not None:
            raise RuntimeError("inactive")
        if balance < len(self.starts) + 50:
            self.s.end = "budget"
            return
        from .solver import choose

        self.pending = choose(self.h)
        if self.pending is None:
            self.s.end = "no proposal"
            return
        return tuple(self.pending)

    def tell(self, starts, c):
        if tuple(starts) != self.starts or self.pending is None:
            raise ValueError("pairing")
        x = self.pending
        self.pending = None
        self.s.observe(x, c)
        if self.s.end in ("pause", "unknown", "repeat"):
            return
        gain = sum(int(z.ok) - int(b.ok) for b, z in zip(self.s.b, c))
        quality = np.mean(
            [
                np.clip((b.quality[0] - z.quality[0]) / 30, -1, 1)
                for b, z in zip(self.s.b, c)
            ]
        )
        self.h.append((x, gain + 0.25 * quality, self.s.hist[-1][1] == "veto"))


def build_scope(scope, version, starts, raws, columns, vectors):
    # Only admissible, fully paired measured columns can be combined.
    if (
        len(set(starts)) != len(starts)
        or len(raws) != len(starts)
        or len(columns) != len(vectors)
    ):
        raise ValueError()
    if not columns or len(columns[0]) != len(starts):
        raise ValueError()
    if any(features(x) is None for x in raws):
        return []
    b = columns[0]
    good = [0]
    for j, c in enumerate(columns[1:], 1):
        if compare(b, b, c) in ("gain", "flat", "quality") and all(t.hit for t in c):
            good.append(j)
    y = np.array([[t.ok for t in columns[j]] for j in good], dtype=int).T
    return draft(
        scope,
        version,
        np.array([features(x) for x in raws]),
        y,
        [vectors[j] for j in good],
    )


def combine(scope, version, starts, raw, b, history):
    book = build_scope(
        scope,
        version,
        starts,
        raw,
        [b] + [v[0] for v in history],
        [list(DEFAULT) + [0] * 6] + [v[1] for v in history],
    )
    combined = []
    counts = {}
    for idx, r in enumerate(raw):
        par = match(book, version, scope, features(r))
        c = b[idx] if par is None else next(c[idx] for c, x in history if x == par)
        if par is not None and c.ok and not b[idx].ok and c.hit:
            counts[tuple(par)] = counts.get(tuple(par), 0) + 1
        combined.append(c)
    if not book or any(counts.get(tuple(e["params"]), 0) < 2 for e in book):
        return [], b
    return book, combined


def candidates(panel, version, raw, history):
    t = panel
    book, c = combine(t.scope, version, t.starts, raw, t.s.b, history)
    if not book or compare(t.s.b, t.s.i, c) not in ("flat", "gain", "quality"):
        return []
    if t.s.end in ("pause", "unknown", "repeat"):
        return []
    if all(z.ok for z in c) or t.s.end == "plateau":
        return book
    return []


def train_arm(scope, version, starts, observations, baseline, execute, budget):
    """Search a paired training panel. Reserve 50 episodes for caller-side regression.
    execute(starts, params) returns a mapping of start keys to measured Outcomes.
    Candidate records must pass independent validation before deployment.
    """
    panel = Panel(scope, starts, baseline)
    history = []
    while not panel.s.end:
        proposal = panel.ask(budget)
        if proposal is None:
            break
        params = list(DEFAULT) + list(proposal)
        pairs = execute(panel.starts, params)
        if set(pairs) != set(starts):
            raise ValueError("Unpaired feedback")
        outcomes = [pairs[k] for k in starts]
        panel.tell(starts, outcomes)
        budget -= len(starts)
        history.append((outcomes, params))
        if panel.s.end in ("unknown", "pause", "repeat"):
            break
        records = candidates(panel, version, observations, history)
        if records:
            return records, panel.s.hist
    return [], panel.s.hist
