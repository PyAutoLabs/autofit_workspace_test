"""
Integration Test: EP With an Exact Linear Factor (IC50)
=======================================================

Dose-response curves of several compounds, whose log IC50s follow a linear regression on known descriptors
of the compounds:

    response_ij = 1 / (1 + 10 ** (log_dose_j - theta_i)) + noise         (the curve of compound i)
    theta_i     = x_i . w + scatter                                      (the regression)

Each curve is an `AnalysisFactor`. The regression is a `LinearGaussianFactor`, which `FactorGraphModel`
accepts like any other factor and `optimise` updates in closed form.

The regression is written in two ways:

 - "separate": one factor for each compound, which connects its theta_i to the weights w. EP describes the
   weights by independent Gaussians between the factors, so their correlation is lost: the means of the weights
   are right, and their widths are not. By how much depends on the covariates. For 39 random sets like this one the
   average width of the weights is 0.70 to 1.10 times the true one, and 0.92 times in the median.
 - "joint": one factor over all the compounds. It keeps the correlation within its update, so the widths are
   right too.

Both are compared with a fit of the whole graph by a sampler, for the posterior and for the time. A sampler gives
the widths to a few percent, so the posterior is also integrated numerically, which this problem allows.

__What It Asserts__

 - The means, widths and evidence of "joint" agree with the numerical integration.
 - The means of "separate" agree too, but the widths of its weights are too small, by about 10%
   on average here.
 - The sampler agrees with the numerical integration within its own errors.
 - Every update succeeded.

__Env__

ENV: real_search
"""

import csv
import os
import time

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

import autofit as af
from autofit import graphical as g

"""
__Data__

Twelve compounds with two descriptors each. The first column of the covariates is the intercept.
"""
rng = np.random.default_rng(24)

n_compounds = 12
weights_true = np.array([-6.0, 0.6, -0.4])
scatter = 0.3
noise = 0.05

log_doses = np.linspace(-9.0, -3.0, 8)
descriptors = rng.normal(0.4, 1.0, size=(n_compounds, 2))
covariates = np.column_stack([np.ones(n_compounds), descriptors])
log_ic50s_true = covariates @ weights_true + rng.normal(0.0, scatter, n_compounds)


def response_from(log_ic50):
    return 1.0 / (1.0 + 10.0 ** (log_doses - log_ic50))


responses = [
    response_from(log_ic50) + rng.normal(0.0, noise, log_doses.size)
    for log_ic50 in log_ic50s_true
]

"""
__Analysis__
"""


class AnalysisCurve(af.Analysis):
    def __init__(self, response):
        super().__init__()
        self.response = response

    def log_likelihood_function(self, instance):
        residual = (self.response - response_from(instance.log_ic50)) / noise
        return -0.5 * np.sum(residual**2)


"""
__Graph__

`LinearGaussianFactor(x, y, sigma, A)` is `y ~ N(A x, sigma ** 2)`. Priors are scalars, so a vector is a list of
priors, and `A` a list with a coefficient (or a column of them) for each.

The priors have to be `GaussianPrior`s for the update to have a closed form.
"""


def make_graph(joint):
    weights = [af.GaussianPrior(mean=m, sigma=2.0) for m in (-6.0, 0.0, 0.0)]
    log_ic50s = [af.GaussianPrior(mean=-6.0, sigma=3.0) for _ in range(n_compounds)]

    curves = [
        af.AnalysisFactor(
            prior_model=af.Collection(log_ic50=log_ic50),
            analysis=AnalysisCurve(response),
            name=f"curve_{i}",
        )
        for i, (log_ic50, response) in enumerate(zip(log_ic50s, responses))
    ]

    if joint:
        # 0 = x_i . w - theta_i, for all the compounds at once.
        regression = [
            g.LinearGaussianFactor(
                [*weights, *log_ic50s],
                y=np.zeros(n_compounds),
                sigma=scatter,
                A=[*covariates.T, *-np.eye(n_compounds)],
                name="regression",
            )
        ]
    else:
        regression = [
            g.LinearGaussianFactor(
                weights, y=log_ic50, sigma=scatter, A=list(row), name=f"regression_{i}"
            )
            for i, (row, log_ic50) in enumerate(zip(covariates, log_ic50s))
        ]

    graph = af.FactorGraphModel(*curves, *regression, use_jax=False)
    return graph, [*weights, *log_ic50s]


"""
__Expectation Propagation__

The run stops when no message changes by more than `residual_tol` of its width in a sweep. The time of each update is
in the `seconds` column of `ep_history.csv`, in the output folder.
"""


def fit_ep(name):
    graph, priors = make_graph(joint=name == "joint")
    paths = af.DirectoryPaths(path_prefix="graphical", name=f"ep_ic50_{name}")

    start = time.perf_counter()
    result = graph.optimise(
        af.LaplaceOptimiser(),
        paths=paths,
        ep_history=af.EPHistory(kl_tol=None, evidence_tol=None, residual_tol=1e-4),
        max_steps=50,
    )
    seconds = time.perf_counter() - start

    with open(paths.output_path / "ep_history.csv") as f:
        rows = list(csv.DictReader(f))

    mean_field = result.updated_ep_mean_field.mean_field
    return {
        "mean": np.array([float(mean_field[prior].mean) for prior in priors]),
        "sigma": np.array([float(mean_field[prior].sigma) for prior in priors]),
        "log_evidence": float(result.updated_ep_mean_field.log_evidence),
        "seconds": seconds,
        "rows": rows,
    }


separate = fit_ep("separate")
joint = fit_ep("joint")

"""
__Sampler__

The graph is an analysis too, which one search can fit. The likelihood of the whole graph includes the density of the
regression factor.

The walkers start within the range of the doses. Half of the steps are dropped as burn-in.
"""


def fit_sampler():
    graph, priors = make_graph(joint=True)
    ranges = [(-6.5, -5.5), (-0.5, 0.5), (-0.5, 0.5)] + [(-7.0, -5.0)] * n_compounds
    search = af.Emcee(
        path_prefix="graphical",
        name="ep_ic50_sampler",
        nwalkers=60,
        nsteps=2500,
        initializer=af.InitializerParamBounds(dict(zip(priors, ranges))),
        auto_correlation_settings=af.AutoCorrelationsSettings(
            check_for_convergence=False
        ),
        seed=1,
        iterations_per_quick_update=10**9,
    )
    start = time.perf_counter()
    result = search.fit(model=graph.global_prior_model, analysis=graph)
    seconds = time.perf_counter() - start

    order = sorted(priors, key=lambda prior: prior.id)
    columns = [order.index(prior) for prior in priors]
    values = np.array(result.samples.parameter_lists)[:, columns]
    return {
        "mean": values.mean(axis=0),
        "sigma": values.std(axis=0),
        "seconds": seconds,
        "samples": result.samples,
    }


"""
__Numerical Integration__

Given the weights, the compounds are independent, so each log IC50 is integrated on a grid of its own, as a function of
the regression's prediction for it. Three weights are left, which are summed on a grid too.
"""


def integrate():
    log_ic50 = np.linspace(-9.0, -3.0, 3001)
    prediction = np.linspace(-9.0, -3.0, 601)
    log_regression = norm.logpdf(log_ic50, prediction[:, None], scatter)

    centre, width = joint["mean"][:3], joint["sigma"][:3]
    axes = [np.linspace(c - 7 * s, c + 7 * s, 61) for c, s in zip(centre, width)]
    w = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    log_density = norm.logpdf(w, [-6.0, 0.0, 0.0], 2.0).sum(axis=1)

    moments = []
    for row, response in zip(covariates, responses):
        residual = (response - response_from(log_ic50[:, None])) / noise
        log_curve = -0.5 * np.sum(residual**2, axis=1)
        log_terms = log_regression + log_curve + norm.logpdf(log_ic50, -6.0, 3.0)
        log_total = logsumexp(log_terms, axis=1)
        terms = np.exp(log_terms - log_total[:, None])
        predicted = w @ row
        log_density += np.interp(predicted, prediction, log_total)
        moments.append(
            [np.interp(predicted, prediction, terms @ log_ic50**k) for k in (1, 2)]
        )

    probability = np.exp(log_density - logsumexp(log_density))
    first, second = np.moveaxis(np.array(moments), 1, 0) @ probability
    first = np.concatenate([probability @ w, first])
    second = np.concatenate([probability @ w**2, second])
    cell = np.prod([axis[1] - axis[0] for axis in axes])
    d_log_ic50 = log_ic50[1] - log_ic50[0]
    return {
        "mean": first,
        "sigma": np.sqrt(second - first**2),
        "log_evidence": logsumexp(log_density)
        + np.log(cell)
        + n_compounds * np.log(d_log_ic50),
    }


sampler = fit_sampler()
exact = integrate()

"""
__Time__

The time per update by kind of factor, against the time of the sampler for the whole graph.
"""


def updates_of(fit, prefix):
    return [row for row in fit["rows"] if row["factor"].startswith(prefix)]


print(f"\n{'':10}{'curve':>14}{'regression':>14}{'updates':>10}{'total':>10}")
for name, fit in (("separate", separate), ("joint", joint)):
    times = [
        1e3 * np.median([float(row["seconds"]) for row in updates_of(fit, prefix)])
        for prefix in ("curve", "regression")
    ]
    print(
        f"{name:10}{times[0]:>11.1f} ms{times[1]:>11.2f} ms"
        f"{len(fit['rows']):>10}{fit['seconds']:>8.1f} s"
    )
print(f"{'sampler':10}{'':38}{sampler['seconds']:>8.1f} s")

"""
__Posterior__
"""
print(f"\n{'weight':10}{'exact':>18}{'separate':>18}{'joint':>18}{'sampler':>18}")
for i in range(3):
    print(
        f"{i:<10}"
        + "".join(
            f"{fit['mean'][i]:>10.4f} ± {fit['sigma'][i]:.3f}"
            for fit in (exact, separate, joint, sampler)
        )
    )
print(
    f"{'evidence':10}{exact['log_evidence']:>18.4f}{separate['log_evidence']:>18.4f}"
    f"{joint['log_evidence']:>18.4f}{'':>18}"
)

ratio = {
    name: fit["sigma"] / exact["sigma"]
    for name, fit in (("separate", separate), ("joint", joint), ("sampler", sampler))
}
offset = {
    name: np.abs(fit["mean"] - exact["mean"]) / exact["sigma"]
    for name, fit in (("separate", separate), ("joint", joint), ("sampler", sampler))
}
for name in ratio:
    print(
        f"{name:10}largest offset {offset[name].max():.3f} sigma, mean width of the "
        f"weights {ratio[name][:3].mean():.3f}, of the log IC50s {ratio[name][3:].mean():.3f}"
    )

"""
__Assertions__
"""
for fit in (separate, joint):
    assert all(row["success"] == "True" for row in fit["rows"])
    assert offset["separate" if fit is separate else "joint"].max() < 0.03

np.testing.assert_allclose(ratio["joint"], 1.0, atol=0.01)
assert abs(joint["log_evidence"] - exact["log_evidence"]) < 0.05

assert 0.86 < ratio["separate"][:3].mean() < 0.95

assert offset["sampler"].max() < 0.2
assert abs(ratio["sampler"].mean() - 1.0) < 0.05

print("\nep_ic50: all checks passed")
