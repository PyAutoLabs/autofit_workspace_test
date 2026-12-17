"""
EP Conformance: BlackJAXNUTS, Gaussian Families
===============================================

Runs NUTS on a JAX likelihood, with the three prior families built from a Gaussian. `ep_blackjax_nuts.py` runs
the others: all five together would pass the 300 second limit on a script. The problem, the checks and
`--full` are described in `conformance.py`.

__Env__

ENV: real_search jax
"""

import autofit as af

from conformance import main

if __name__ == "__main__":
    main(
        searches={
            "BlackJAXNUTS": (lambda: af.BlackJAXNUTS(seed=1), (True,), True, False),
        },
        nightly=[("Gaussian", 2), ("TruncatedGaussian", 2), ("LogGaussian", 2)],
    )
