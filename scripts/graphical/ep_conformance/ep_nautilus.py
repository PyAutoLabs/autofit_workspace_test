"""
EP Conformance: Nautilus
========================

Runs Nautilus as the factor search of EP, with one neural network per bound instead of four to save time. The
problem, the checks and `--full` are described in `conformance.py`.

__Env__

ENV: real_search jax
"""

import autofit as af

from conformance import main

if __name__ == "__main__":
    main(
        searches={
            "Nautilus": (
                lambda: af.Nautilus(
                    n_live=200, n_networks=1, seed=1, number_of_cores=1
                ),
                (False, True),
                True,
                True,
            ),
        },
        nightly=[("Uniform", 2)],
    )
