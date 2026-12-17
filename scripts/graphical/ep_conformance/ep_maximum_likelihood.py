"""
EP Conformance: Maximum-Likelihood Searches
===========================================

Checks that EP refuses each search that returns a single point, which has no width to pass on. The problem,
the checks and `--full` are described in `conformance.py`.

__Env__

ENV: real_search jax
"""

import autofit as af

from conformance import main

if __name__ == "__main__":
    main(
        searches={
            "Drawer": (lambda: af.Drawer(), (False,), False, False),
            "BFGS": (lambda: af.BFGS(), (False, True), False, False),
            "LBFGS": (lambda: af.LBFGS(), (False, True), False, False),
            "MultiStartAdam": (lambda: af.MultiStartAdam(), (True,), False, False),
            "MultiStartADABelief": (
                lambda: af.MultiStartADABelief(),
                (True,),
                False,
                False,
            ),
            "MultiStartLion": (lambda: af.MultiStartLion(), (True,), False, False),
            "MultiStartProdigy": (
                lambda: af.MultiStartProdigy(),
                (True,),
                False,
                False,
            ),
        },
        nightly=[("Uniform", 2)],
    )
