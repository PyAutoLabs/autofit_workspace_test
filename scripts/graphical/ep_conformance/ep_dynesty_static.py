"""
EP Conformance: DynestyStatic
=============================

Runs DynestyStatic, the quickest nested sampler here, with every prior family and with three factors. The
problem, the checks and `--full` are described in `conformance.py`.

__Env__

ENV: real_search jax
"""

import autofit as af

from conformance import PRIORS, main

if __name__ == "__main__":
    main(
        searches={
            "DynestyStatic": (
                lambda: af.DynestyStatic(nlive=200, seed=1, number_of_cores=1),
                (False, True),
                True,
                True,
            ),
        },
        nightly=[(prior, 2) for prior in PRIORS] + [("Uniform", 3)],
    )
