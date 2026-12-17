"""
EP Conformance: Zeus
====================

Runs Zeus as the factor search of EP. The problem, the checks and `--full` are described in `conformance.py`.

__Env__

ENV: real_search jax
"""

import autofit as af

from conformance import main

if __name__ == "__main__":
    main(
        searches={
            "Zeus": (
                lambda: af.Zeus(nwalkers=30, nsteps=250),
                (False,),
                True,
                False,
            ),
        },
        nightly=[("Uniform", 2)],
    )
