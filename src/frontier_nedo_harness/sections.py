# SPDX-License-Identifier: Apache-2.0
"""Cross-section data of wire bundles and hoses (SI units).

Bundle and hose stiffness is an effective bending stiffness ``EI`` (N m^2), as identified on
cables in bending tests with nonlinear beam theory. For a taped automotive bundle of
diameter ``d`` the effective modulus ``E_eff = 64 EI / (pi d^4)`` is about 1-5 MPa for 5-30 mm
bundles (EI 1e-4 .. 5e-2 N m^2), far below copper (117 GPa), because the strands slide against
each other. Measured bundles differ by a factor of several with tape, conduit and wire
count: set the modulus per bundle when measurements exist.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    """One cable, bundle or hose cross-section."""

    diameter: float  # m, outer
    ei: float  # N m^2, effective bending stiffness
    ea: float  # N, physical axial stiffness (reported strain uses this)
    linear_density: float  # kg/m
    min_bend_ratio: float  # allowed minimum bend radius / diameter

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def min_bend_radius(self) -> float:
        return self.min_bend_ratio * self.diameter


def bundle(
    diameter: float,
    *,
    effective_modulus: float = 2.0e6,
    copper_fill: float = 0.2,
    insulation_fill: float = 0.4,
    min_bend_ratio: float = 6.0,
) -> Section:
    """A taped wire bundle of the given diameter.

    ``EI = E_eff pi d^4 / 64``. Wires fill about 60 % of the bundle section and copper is
    about a third of a wire's area for 0.35-2.5 mm^2 conductors, so copper fills 0.2 and PVC
    insulation and tape (1400 kg/m^3) 0.4. ``EA`` comes from the copper (117 GPa). Linear
    density is 0.05 kg/m at 5 mm and 1.7 kg/m at 30 mm. The allowed bend radius of taped
    bundles is commonly 5-10 diameters; 6 is the default.
    """
    area = math.pi * diameter**2 / 4.0
    ei = effective_modulus * math.pi * diameter**4 / 64.0
    ea = copper_fill * 117e9 * area
    rho = area * (copper_fill * 8960.0 + insulation_fill * 1400.0)
    return Section(diameter, ei, ea, rho, min_bend_ratio)


def hose(
    outer_diameter: float,
    wall: float,
    *,
    modulus: float = 8.0e6,
    rubber_density: float = 1200.0,
    filled: bool = True,
    min_bend_ratio: float = 5.0,
) -> Section:
    """A fabric-reinforced EPDM coolant hose, optionally filled with coolant.

    ``EI = E pi (D^4 - d^4) / 64`` with an effective wall modulus of 5-20 MPa; 8 MPa gives
    EI = 0.28 N m^2 for a 32 x 4 mm hose. Coolant (50 % glycol, 1070 kg/m^3) adds to the mass.
    The allowed bend radius of moulded hoses is about 5 outer diameters.
    """
    inner = outer_diameter - 2.0 * wall
    wall_area = math.pi * (outer_diameter**2 - inner**2) / 4.0
    ei = modulus * math.pi * (outer_diameter**4 - inner**4) / 64.0
    rho = wall_area * rubber_density + (math.pi * inner**2 / 4.0 * 1070.0 if filled else 0.0)
    return Section(outer_diameter, ei, modulus * wall_area, rho, min_bend_ratio)


def custom(
    diameter: float,
    ei: float,
    ea: float,
    linear_density: float,
    *,
    min_bend_radius: float | None = None,
    min_bend_ratio: float = 6.0,
) -> Section:
    """A section from measured values; ``min_bend_radius`` (m) overrides the ratio."""
    ratio = min_bend_radius / diameter if min_bend_radius is not None else min_bend_ratio
    return Section(diameter, ei, ea, linear_density, ratio)


def model_axial_stiffness(section: Section, spacing: float, ratio: float) -> float:
    """Axial stiffness used in the solve: ``min(EA, ratio * EI / l^2)``.

    Copper bundles are 1e5-1e7 times stiffer axially than in bending per element. The route
    is set by bending, gravity, clips and contact; solving with the physical EA makes every
    step as stiff as a steel wire and gains nothing. With ``ratio`` 100 the model stretches
    less than 1e-3 under the loads of the scenarios, and the axial force (set by
    equilibrium) is kept. Reported strain is that force over the physical EA.
    """
    return min(section.ea, ratio * section.ei / spacing**2)
