"""Climate and environmental macroeconomics for puremacro.

Contains:
- Forward simulator of the DICE-2016R model (Nordhaus 2017); nothing is optimised.
- Social cost of carbon (SCC) on a simulated path under a user-supplied carbon-tax path.
- Multi-reservoir carbon cycle and climate temperature anomaly dynamics.
- Spatial climate integrated assessment model (:class:`SpatialClimateIAM`).
- Empirical climate econometrics: degree-day builders, annual panel LPs,
  within-year-quintile mediation LPs, and monthly distributed-lag models.
"""
from puremacro.climate.annual_lp import climate_annual_lp
from puremacro.climate.degree_days import (
    compute_annual_cdd_hdd,
    compute_monthly_cdd_hdd,
)
from puremacro.climate.dice import DICEResult, simulate_dice_model
from puremacro.climate.mediation import climate_mediation_lp
from puremacro.climate.monthly_dl import monthly_dl
from puremacro.climate.spatial_iam import (
    SpatialClimateIAM,
    SpatialClimateIAMResult,
    solve_spatial_climate_iam,
)

__all__ = [
    "DICEResult",
    "simulate_dice_model",
    "SpatialClimateIAM",
    "SpatialClimateIAMResult",
    "solve_spatial_climate_iam",
    "climate_annual_lp",
    "compute_monthly_cdd_hdd",
    "compute_annual_cdd_hdd",
    "climate_mediation_lp",
    "monthly_dl",
]
