"""
EP Conformance: Laplace
=======================

Runs the Laplace optimiser in both projection modes, with every prior family. The problem, the checks and
`--full` are described in `conformance.py`.

__Env__

ENV: real_search jax
"""

import autofit as af

from conformance import PRIORS, main

if __name__ == "__main__":
    main(
        searches={
            "Laplace mode": (
                lambda: af.LaplaceOptimiser(projection="mode"),
                (False, True),
                True,
                True,
            ),
            "Laplace moments": (
                lambda: af.LaplaceOptimiser(projection="moments"),
                (False, True),
                True,
                True,
            ),
        },
        nightly=[(prior, n) for prior in PRIORS for n in (2, 3)],
    )
