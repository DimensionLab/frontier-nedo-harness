# SPDX-License-Identifier: Apache-2.0
"""Cable, hose and wiring-harness routing on the Frontier learned-solver SDK.

Problems for packaging checks in vehicles and aircraft: slack, bundling (clips, ties,
breakouts), contact with walls and brackets, moving parts (door hinge, seat track, engine
roll) and assembly paths. Physics comes from :mod:`frontier_nedo` (rod network, clips,
ties, contact); any registered learned solver steps them.

    from frontier.solvers import build_problem
    problem = build_problem("harness/harness_door", {"open_angle": 1.2}, generator)

:mod:`.routing` reads routing files (JSON, centre-line CSV), :mod:`.vtk` writes ParaView
files and :mod:`.check` verifies a solver against the converged solution with the
packaging outputs.
"""

from __future__ import annotations

from .builder import HarnessBuilder, HarnessProblem
from .routing import load_routing, problem_from_routing
from .scenarios import PROBLEMS
from .sections import Section, bundle, hose

__all__ = [
    "PROBLEMS",
    "HarnessBuilder",
    "HarnessProblem",
    "Section",
    "bundle",
    "hose",
    "load_routing",
    "problem_from_routing",
]
__version__ = "0.1.0"
