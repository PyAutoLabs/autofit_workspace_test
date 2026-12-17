"""
EP Conformance: DynestyDynamic
==============================

Runs DynestyDynamic as the factor search of EP. Its default target of 10000 effective samples is cut to 2000,
to stay within the 300 second limit on a script. The problem, the checks and `--full` are described in
`conformance.py`.

__Env__

ENV: real_search jax
"""

import autofit as af

from conformance import main

if __name__ == "__main__":
    main(
        searches={
            "DynestyDynamic": (
                lambda: af.DynestyDynamic(
                    nlive_init=200, n_effective=2000, seed=1, number_of_cores=1
                ),
                (False, True),
                True,
                True,
            ),
        },
        nightly=[("Uniform", 2)],
    )
