"""
EP Conformance: BlackJAXNUTS
============================

Runs NUTS on a JAX likelihood, with the uniform and log-uniform prior families. `ep_blackjax_nuts_gaussian.py`
runs the others: all five together would pass the 300 second limit on a script. The problem, the checks and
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
        nightly=[("Uniform", 2), ("LogUniform", 2)],
    )
