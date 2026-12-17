"""
EP Conformance: NSS and SMC
===========================

Runs the BlackJAX searches that estimate an evidence, on a JAX likelihood. SMC has 2000 particles: with its
default of 256, the mean of three factors scatters by a quarter of a width from seed to seed. The problem, the
checks and `--full` are described in `conformance.py`.

__Env__

ENV: real_search jax
"""

import autofit as af

from conformance import main

if __name__ == "__main__":
    main(
        searches={
            "NSS": (lambda: af.NSS(), (True,), True, True),
            "SMC": (lambda: af.SMC(num_particles=2000, seed=1), (True,), True, True),
        },
        nightly=[("Uniform", 2)],
    )
