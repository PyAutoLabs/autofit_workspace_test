"""
EP Conformance: Shared Problem and Checks
=========================================

Expectation propagation (EP) runs a non-linear search on each factor of a graph. This folder checks that
every search PyAutoFit offers gives the right answer inside EP, for every prior family (PyAutoFit#1868).
This module holds the problem and the checks; each other script in the folder runs one kind of search.

__Problem__

Each factor has a Gaussian likelihood of a parameter `x` that all factors share, and of a parameter of its own:

    log L_i = -0.5 ((x - m_i) / s_i)^2 - 0.5 (y_i - 5)^2        y_i ~ Uniform(0, 10)

with (m, s) = (1.6, 0.2), (1.2, 0.4) and, for three factors, (1.5, 0.6). The prior of `x` is one of the five
families. The posterior of `x` and the evidence follow by quadrature, with prior densities from `scipy`.

__Checks__

    shared mean        within 0.25 exact widths
    shared width       within 15%
    own parameters     mean within 0.25 of 5 and width within 15% of 1, after three sweeps
    log evidence       within 0.3, for a search that estimates one; otherwise EP must report none

A search EP cannot support has to be refused with `af.exc.SearchException`.

The tolerances leave room for sampling noise at these small budgets, and still catch the error the suite was
written for. Before PyAutoFit#1862, Emcee, Zeus and Nautilus ignored the messages of the other factors: with a
Uniform prior the shared mean was 0.4 widths out and the log evidence more than 9. Do not loosen a tolerance to
make a cell pass; give the search a larger budget.

Every cell writes to its own temporary output folder. EP names a factor's folder by the factor alone, so in a
shared folder a cell would return the results of another search or prior (`ep_restores_another_models_results`).

`KNOWN_FAILURES` lists what is wrong today with its PyAutoMind bug prompt. A known failure that starts to pass
fails the script, so the fix has to remove the entry.

__Usage__

Each script runs a nightly selection; `--full` runs every prior family with two and three factors, and both the
NumPy and JAX likelihoods where the search takes either:

    python scripts/graphical/ep_conformance/ep_dynesty_static.py --full

The fast half of the suite, which checks each search's prior directly, is PyAutoFit's
`test_autofit/graphical/functionality/test_ep_conformance.py`.

__Env__

Run on its own, this module only prints the exact answers.

ENV: real_search jax
"""

import logging
import random
import sys
import tempfile
import time

import numpy as np
from scipy import stats

import autofit as af
import autofit.graphical as g
from autonerves import conf

PRIORS = {
    "Uniform": (af.UniformPrior, (0.0, 2.5), stats.uniform(0.0, 2.5)),
    "LogUniform": (af.LogUniformPrior, (1e-2, 1e2), stats.loguniform(1e-2, 1e2)),
    "Gaussian": (af.GaussianPrior, (1.0, 0.5), stats.norm(1.0, 0.5)),
    "TruncatedGaussian": (
        af.TruncatedGaussianPrior,
        (1.0, 0.5, 0.0, 2.0),
        stats.truncnorm(-2.0, 2.0, 1.0, 0.5),
    ),
    "LogGaussian": (af.LogGaussianPrior, (0.0, 0.5), stats.lognorm(0.5)),
}

LIKELIHOODS = ((1.6, 0.2), (1.2, 0.4), (1.5, 0.6))

#: (search, prior family or None for all): (the check that fails, its PyAutoMind bug prompt).
KNOWN_FAILURES = {
    **{
        (search, None): ("evidence", "ep_log_evidence_without_factor_evidence")
        for search in ("Emcee", "Zeus", "BlackJAXNUTS")
    },
    **{
        (search, None): ("refused", "ep_accepts_maximum_likelihood_searches")
        for search in (
            "Drawer",
            "BFGS",
            "LBFGS",
            "MultiStartAdam",
            "MultiStartADABelief",
            "MultiStartLion",
            "MultiStartProdigy",
        )
    },
    ("Laplace moments", "TruncatedGaussian"): (
        "evidence",
        "ep_moments_inner_transform_jacobian",
    ),
}


class SharedGaussian(af.Analysis):
    def __init__(self, mean, sigma, use_jax):
        super().__init__(use_jax=use_jax)
        self.mean = mean
        self.sigma = sigma

    def log_likelihood_function(self, instance):
        return (
            -0.5 * ((instance.centre - self.mean) / self.sigma) ** 2
            - 0.5 * (instance.sigma - 5.0) ** 2
        )


def exact_from(prior, n_factors):
    """
    Mean and width of the shared posterior and the log evidence, by quadrature.
    """
    reference = PRIORS[prior][2]
    x = np.linspace(max(reference.ppf(0.0), -3.0), min(reference.ppf(1.0), 6.0), 200001)
    density = reference.pdf(x) * np.exp(
        sum(-0.5 * ((x - m) / s) ** 2 for m, s in LIKELIHOODS[:n_factors])
    )
    integral = np.trapezoid(density, x)
    mean = np.trapezoid(x * density, x) / integral
    sigma = np.sqrt(np.trapezoid((x - mean) ** 2 * density, x) / integral)
    own_evidence = np.log(np.sqrt(2.0 * np.pi) / 10.0)
    return mean, sigma, np.log(integral) + n_factors * own_evidence


def run_ep(optimiser, prior, n_factors, use_jax):
    """
    Moments of the shared parameter, of each factor's own, and the log evidence, from EP.
    """
    cls, arguments, _ = PRIORS[prior]
    shared = cls(*arguments)
    factors = []
    for mean, sigma in LIKELIHOODS[:n_factors]:
        model = af.Model(af.ex.Gaussian, centre=shared, normalization=1.0)
        model.sigma = af.UniformPrior(0.0, 10.0)
        factors.append(
            g.AnalysisFactor(model, analysis=SharedGaussian(mean, sigma, use_jax))
        )
    factor_graph = g.FactorGraphModel(*factors)
    approx = g.EPOptimiser(
        factor_graph.graph,
        default_optimiser=optimiser,
        ep_history=af.EPHistory(kl_tol=None, evidence_tol=None),
    ).run(factor_graph.mean_field_approximation(), max_steps=3)

    def moments(prior_, message):
        posterior = prior_.with_message(message)
        x = np.array([posterior.value_for(u) for u in (np.arange(2000) + 0.5) / 2000])
        return float(x.mean()), float(x.std())

    return (
        moments(shared, approx.mean_field[shared]),
        [moments(p, m) for p, m in approx.mean_field.items() if p != shared],
        approx.log_evidence,
    )


def failed_checks(name, optimiser, prior, n_factors, use_jax, supported, has_evidence):
    """
    Run one cell.

    Returns
    -------
    The names of the checks that failed, and a line describing the result.
    """
    try:
        (mean, sigma), own, log_evidence = run_ep(optimiser, prior, n_factors, use_jax)
    except af.exc.SearchException as error:
        return ([] if not supported else ["raised"]), str(error)[:80]

    if not supported:
        return ["refused"], f"accepted: {mean:.3f} +/- {sigma:.3g}"

    exact_mean, exact_sigma, exact_evidence = exact_from(prior, n_factors)
    if has_evidence:
        evidence_ok = abs(log_evidence - exact_evidence) <= 0.3
    else:
        evidence_ok = log_evidence is None or bool(np.isnan(log_evidence))

    # Written so that a nan fails.
    checks = {
        "mean": abs(mean - exact_mean) <= 0.25 * exact_sigma,
        "width": abs(sigma / exact_sigma - 1.0) <= 0.15,
        "own": len(own) == n_factors
        and all(abs(m - 5.0) <= 0.25 and abs(s - 1.0) <= 0.15 for m, s in own),
        "evidence": evidence_ok,
    }
    evidence = "None" if log_evidence is None else f"{log_evidence:.3f}"
    return [check for check, ok in checks.items() if not ok], (
        f"{mean:.3f} +/- {sigma:.3f} (exact {exact_mean:.3f} +/- {exact_sigma:.3f}), "
        f"log Z {evidence} (exact {exact_evidence:.3f})"
    )


def main(searches, nightly):
    """
    Run the cells of one script, print its table and exit 1 on an unexpected result.

    Parameters
    ----------
    searches
        For each search name: a function building it, then `jax` (the `use_jax` values
        `--full` runs; the first is the nightly one), `supported` and `has_evidence`.
    nightly
        The (prior family, number of factors) pairs run without `--full`.
    """
    logging.disable(logging.INFO)
    full = "--full" in sys.argv[1:]
    cells = [(prior, n) for n in (2, 3) for prior in PRIORS] if full else nightly

    bad = 0
    total = 0
    for name, (build, jax, supported, has_evidence) in searches.items():
        for use_jax in jax if full else jax[:1]:
            for prior, n_factors in cells:
                random.seed(1)
                np.random.seed(1)
                start = time.time()
                with tempfile.TemporaryDirectory() as output:
                    conf.instance.output_path = output
                    failed, detail = failed_checks(
                        name,
                        build(),
                        prior,
                        n_factors,
                        use_jax,
                        supported,
                        has_evidence,
                    )
                known = KNOWN_FAILURES.get(
                    (name, prior), KNOWN_FAILURES.get((name, None))
                )
                expected = [known[0]] if known else []
                if failed == expected:
                    outcome = f"KNOWN ({known[1]})" if known else "pass"
                else:
                    bad += 1
                    outcome = f"FAIL {failed}, expected {expected}"
                total += 1
                print(
                    f"{name:20s} {prior:18s} {n_factors} factors "
                    f"{'JAX  ' if use_jax else 'NumPy'} {time.time() - start:6.1f}s  "
                    f"{outcome}: {detail}",
                    flush=True,
                )

    print(f"EP CONFORMANCE: {'FAIL' if bad else 'PASS'} ({total - bad}/{total})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    for prior_ in PRIORS:
        for n_factors_ in (2, 3):
            mean_, sigma_, evidence_ = exact_from(prior_, n_factors_)
            print(
                f"{prior_:18s} {n_factors_} factors: "
                f"{mean_:.4f} +/- {sigma_:.4f}, log Z {evidence_:.4f}"
            )
