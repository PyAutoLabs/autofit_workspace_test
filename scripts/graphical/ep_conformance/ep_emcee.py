"""
EP Conformance: Emcee
=====================

Runs Emcee as the factor search of EP. The problem, the checks and `--full` are described in `conformance.py`.

__Env__

ENV: real_search jax
"""

import autofit as af

from conformance import main

if __name__ == "__main__":
    main(
        searches={
            "Emcee": (
                lambda: af.Emcee(nwalkers=30, nsteps=1000),
                (False,),
                True,
                False,
            ),
        },
        nightly=[("Uniform", 2)],
    )
