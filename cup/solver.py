"""Optional CPU Bayesian proposals for six action offsets."""

import numpy as np
import torch
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood


def propose(records, dim):
    torch.manual_seed(163 + len(records))
    X = torch.tensor([r[0] for r in records], dtype=torch.double)
    Y = torch.tensor([r[1:] for r in records], dtype=torch.double)
    pool = (
        torch.quasirandom.SobolEngine(dim, scramble=True, seed=417).draw(1024).double()
    )
    # balanced cold start, then all 63 nonempty subsets compete
    if dim != 6 or len(X) < 1:
        raise ValueError()
    if len(X) < 4:
        mask = torch.arange(dim) % 3 == len(X) - 1
        return torch.where(mask, pool[len(X) - 1], 0.5).tolist()
    masks = ((torch.arange(len(pool))[:, None] % 63 + 1) >> torch.arange(dim)) & 1
    pool = torch.where(masks.bool(), pool, 0.5)
    model = SingleTaskGP(X, Y, train_Yvar=torch.full_like(Y, 1e-5))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    f = qLogNoisyExpectedImprovement(
        model,
        X_baseline=X,
        objective=GenericMCObjective(lambda Z, X=None: Z[..., 0]),
        constraints=[lambda Z: Z[..., 1]],
        sampler=SobolQMCNormalSampler(torch.Size([64])),
        prune_baseline=False,
    )
    pool = pool[torch.cdist(pool, X).min(1).values > 0.05]
    with torch.no_grad():
        val = torch.cat([f(x.unsqueeze(1)) for x in pool.split(64)])
    if not torch.isfinite(val).all():
        raise RuntimeError("Nonfinite acquisition values")
    return pool[val.argmax()].tolist()


def choose(hist):
    if len(hist) >= 12:
        return None
    data = [[[0.5] * 6, 0.0, -1.0]]
    for x, reward, veto in hist:
        if not np.isfinite([*x, reward]).all() or len(x) != 6 or max(map(abs, x)) > 1:
            raise ValueError()
        data.append([[(a + 1) / 2 for a in x], float(reward), 1.0 if veto else -1.0])
    try:
        out = propose(data, 6)
    except (ValueError, RuntimeError, AssertionError) as exc:
        raise RuntimeError("no admissible model; keep default") from exc
    return [2 * t - 1 for t in out]
