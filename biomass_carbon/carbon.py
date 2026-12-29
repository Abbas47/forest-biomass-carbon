"""Aboveground stock-density conversions, not offset-credit calculations."""

import numpy as np


def carbon_density(agb_mg_ha, fraction=.47):
    """Mg dry aboveground biomass/ha -> Mg C/ha, conditional on carbon fraction."""
    agb = np.asarray(agb_mg_ha, dtype=float)
    if not np.isfinite(fraction) or not 0 < fraction <= 1 or np.any(~np.isfinite(agb)) or np.any(agb < 0):
        raise ValueError("Nonnegative finite AGB and a carbon fraction in (0, 1] are required")
    return agb * fraction


def co2_stock_equivalent(agb_mg_ha, fraction=.47):
    """Mg CO2/ha equivalent mass of stored aboveground C; not avoided emissions."""
    return carbon_density(agb_mg_ha, fraction) * (44 / 12)
