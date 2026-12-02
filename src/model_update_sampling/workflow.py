"""Design-based weighted log-ratio workflow from the FPEAM case study."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import t


@dataclass(frozen=True)
class PilotDesign:
    ids: tuple
    _frame: pd.DataFrame = field(repr=False)
    _id_col: str
    _seed: int


@dataclass(frozen=True)
class StudyDesign:
    ids: tuple
    evaluation_ids: tuple
    allocation: pd.DataFrame = field(repr=False)
    precision: pd.DataFrame = field(repr=False)
    _pilot: PilotDesign = field(repr=False)
    _margin: float
    _alpha: float

    @property
    def additional_ids(self) -> tuple:
        """Main-draw IDs not already evaluated in the pilot."""
        pilot_ids = set(self._pilot.ids)
        return tuple(unit for unit in self.ids if unit not in pilot_ids)


@dataclass(frozen=True)
class EquivalenceResult:
    family_status: str
    endpoints: pd.DataFrame


def design_pilot(
    frame: pd.DataFrame,
    *,
    id_col: str,
    seed: int,
    strata: str | None = None,
    weight_col: str | None = None,
    per_stratum: int = 4,
) -> PilotDesign:
    """Draw a balanced pilot; take every unit in strata smaller than per_stratum."""
    if not isinstance(per_stratum, int) or per_stratum < 2:
        raise ValueError("per_stratum must be an integer of at least two")
    if id_col in {"endpoint", "log_ratio"}:
        raise ValueError("id_col must differ from endpoint and log_ratio")
    columns = {id_col} | {c for c in (strata, weight_col) if c is not None}
    if not columns.issubset(frame) or not frame.columns.is_unique:
        raise ValueError("frame must contain the specified columns without duplicate names")
    if len(frame) < 2 or frame[id_col].isna().any() or not frame[id_col].is_unique:
        raise ValueError("frame needs at least two units with unique, nonmissing IDs")
    groups = frame[strata] if strata is not None else "ALL"
    weights = pd.to_numeric(frame[weight_col]) if weight_col is not None else 1.0
    canonical = pd.DataFrame({"unit": frame[id_col], "stratum": groups, "weight": weights})
    if canonical.stratum.isna().any():
        raise ValueError("strata cannot be missing")
    if (
        not np.isfinite(canonical.weight.to_numpy(dtype=float, na_value=np.nan)).all()
        or (canonical.weight <= 0).any()
        or not np.isfinite(canonical.weight.sum())
    ):
        raise ValueError("weights and their frame total must be finite and positive")
    canonical = canonical.sort_values("unit").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    ids = {
        unit
        for _, group in canonical.groupby("stratum", sort=True, observed=True)
        for unit in rng.choice(group.unit.to_numpy(), min(len(group), per_stratum), replace=False)
    }
    return PilotDesign(
        tuple(canonical.loc[canonical.unit.isin(ids), "unit"]), canonical, id_col, seed
    )


def _members(pilot: PilotDesign, ids: tuple, outcomes: pd.DataFrame) -> pd.DataFrame:
    required = {pilot._id_col, "endpoint", "log_ratio"}
    if not required.issubset(outcomes) or not outcomes.columns.is_unique:
        raise ValueError("outcomes require the ID column, endpoint, and log_ratio")
    data = outcomes[[pilot._id_col, "endpoint", "log_ratio"]].copy()
    data.columns = ["unit", "endpoint", "log_ratio"]
    if (
        data.endpoint.isna().any()
        or not data.endpoint.map(lambda x: isinstance(x, str) and bool(x)).all()
    ):
        raise ValueError("endpoints must be nonempty strings")
    data["log_ratio"] = pd.to_numeric(data.log_ratio)
    if not np.isfinite(data.log_ratio.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("log ratios must be finite")
    if (
        not len(data)
        or data.unit.isna().any()
        or data.duplicated(["unit", "endpoint"]).any()
        or set(data.unit) != set(ids)
        or not data.groupby("endpoint").size().eq(len(ids)).all()
    ):
        raise ValueError("supply exactly one outcome per selected ID and endpoint, and no others")
    data = data.merge(pilot._frame, on="unit", validate="many_to_one")
    data["z"] = data.log_ratio * data.weight
    if not np.isfinite(data.z).all():
        raise ValueError("weighted log ratios must be finite")
    return data


def _sizes(pilot: PilotDesign) -> pd.Series:
    return pilot._frame.groupby("stratum", sort=True, observed=True).size()


def _allocation(sizes: pd.Series, n: int) -> pd.Series:
    # Minimum two per noncertainty stratum; largest remainder of remaining capacity.
    allocation = sizes.clip(upper=2).to_numpy().copy()
    population = sizes.to_numpy()
    remaining = n - allocation.sum()
    if remaining:
        capacity = population - allocation
        raw = remaining * capacity / capacity.sum()
        extra = np.minimum(np.floor(raw).astype(int), capacity)
        allocation += extra
        order = sorted(
            np.flatnonzero(allocation < population),
            key=lambda i: (
                -(raw[i] - np.floor(raw[i])),
                -(population[i] - allocation[i]),
                str(sizes.index[i]),
            ),
        )
        for i in order[: n - allocation.sum()]:
            allocation[i] += 1
    return pd.Series(allocation, index=sizes.index, name="sample_n")


def _variance_coefficients(sizes: pd.Series, allocation: pd.Series) -> pd.Series:
    return sizes**2 * (1 - allocation / sizes) / allocation


def _df(sizes: pd.Series, allocation: pd.Series) -> int:
    return int((allocation[sizes > allocation] - 1).sum())


def _summaries(data: pd.DataFrame, sizes: pd.Series, total_weight: float):
    grouped = data.groupby(["endpoint", "stratum"], observed=True).z
    totals = grouped.sum().unstack()
    counts = data.groupby("stratum", observed=True).unit.nunique().reindex(sizes.index)
    means = (totals * sizes / counts).sum(axis=1) / total_weight
    variances = grouped.var(ddof=1).unstack().reindex(columns=sizes.index)
    # Singleton strata are drawn with certainty and contribute no sampling variance.
    variances.loc[:, sizes.eq(1)] = 0.0
    if not np.isfinite(variances.to_numpy()).all() or not np.isfinite(means).all():
        raise ValueError("sample summaries are nonfinite")
    return means, variances, counts


def plan_study(
    pilot: PilotDesign,
    pilot_outcomes: pd.DataFrame,
    *,
    seed: int,
    margin: float = 0.05,
    alpha: float = 0.05,
    target_half_width: float | Mapping[str, float] | None = None,
    max_units: int | None = None,
) -> StudyDesign:
    """Choose the smallest feasible main size, then draw it from the full frame.

    Defaults to the pilot estimate's distance to the nearer log equivalence bound.
    max_units caps the main draw, not the combined count of distinct evaluations.
    """
    if not 0 < margin < 1 or not 0 < alpha < 0.5:
        raise ValueError("margin must be between 0 and 1 and alpha between 0 and 0.5")
    if seed == pilot._seed:
        raise ValueError("use a different seed for the independent main draw")
    sizes = _sizes(pilot)
    total_weight = float(pilot._frame.weight.sum())
    means, variances, _ = _summaries(
        _members(pilot, pilot.ids, pilot_outcomes), sizes, total_weight
    )
    if target_half_width is None:
        target = pd.Series(
            np.minimum(abs(means - math.log1p(-margin)), abs(means - math.log1p(margin))),
            index=means.index,
        )
    elif isinstance(target_half_width, Mapping):
        if set(target_half_width) != set(means.index):
            raise ValueError("specify a target half-width for every pilot endpoint")
        target = pd.Series(target_half_width, dtype=float).reindex(means.index)
    else:
        target = pd.Series(target_half_width, index=means.index, dtype=float)
    if (
        not np.isfinite(target).all()
        or (target < 0).any()
        or (target_half_width is not None and (target == 0).any())
    ):
        raise ValueError("explicit target half-widths must be finite and positive")
    cap = len(pilot._frame) if max_units is None else max_units
    if not isinstance(cap, int) or not 1 <= cap <= len(pilot._frame):
        raise ValueError("max_units must be an integer between 1 and the frame size")
    for n in range(int(sizes.clip(upper=2).sum()), cap + 1):
        allocation = _allocation(sizes, n)
        df = _df(sizes, allocation)
        critical = t.ppf(1 - alpha / len(means), df) if df else 0.0
        se = np.sqrt(variances @ _variance_coefficients(sizes, allocation)) / total_weight
        half_width = critical * se
        if (half_width <= target).all():
            break
    else:
        raise ValueError("no main sample within the budget meets the pilot precision targets")
    rng = np.random.default_rng(seed)
    selected = set()
    for stratum, group in pilot._frame.groupby("stratum", sort=True, observed=True):
        selected.update(
            group.unit.iloc[np.sort(rng.choice(len(group), allocation[stratum], replace=False))]
        )
    ids = tuple(pilot._frame.loc[pilot._frame.unit.isin(selected), "unit"])
    evaluation_ids = tuple(
        pilot._frame.loc[pilot._frame.unit.isin(selected | set(pilot.ids)), "unit"]
    )
    allocation_table = pd.DataFrame(
        {"population_n": sizes, "sample_n": allocation, "inclusion_probability": allocation / sizes}
    )
    precision = pd.DataFrame(
        {
            "pilot_mean_log_ratio": means,
            "target_half_width": target,
            "planned_half_width": half_width,
            "planned_standard_error": se,
        }
    )
    return StudyDesign(ids, evaluation_ids, allocation_table, precision, pilot, margin, alpha)


def _classify(low: float, high: float, margin: float) -> str:
    lower, upper = math.log(1 - margin), math.log(1 + margin)
    if low > lower + 1e-12 and high < upper - 1e-12:
        return "equivalent"
    if high < lower - 1e-12 or low > upper + 1e-12:
        return "meaningfully_changed"
    return "inconclusive"


def evaluate_equivalence(
    study: StudyDesign, main_outcomes: pd.DataFrame, *, margin: float | None = None
) -> EquivalenceResult:
    """Evaluate only the main draw, with design-based variance and Bonferroni TOST."""
    decision_margin = study._margin if margin is None else margin
    if not 0 < decision_margin < 1:
        raise ValueError("margin must be between 0 and 1")
    pilot = study._pilot
    sizes = _sizes(pilot)
    total_weight = float(pilot._frame.weight.sum())
    means, variances, counts = _summaries(
        _members(pilot, study.ids, main_outcomes), sizes, total_weight
    )
    if set(means.index) != set(study.precision.index):
        raise ValueError("main outcomes must contain the same endpoints as the pilot")
    degrees_freedom = _df(sizes, counts)
    se = np.sqrt(variances @ _variance_coefficients(sizes, counts)) / total_weight
    critical = t.ppf(1 - study._alpha / len(means), degrees_freedom) if degrees_freedom else 0.0
    endpoints = pd.DataFrame(
        {
            "mean_log_ratio": means,
            "standard_error": se,
            "ci_low": means - critical * se,
            "ci_high": means + critical * se,
            "percent_change": 100 * np.expm1(means),
            "degrees_freedom": degrees_freedom,
        }
    )
    endpoints["status"] = [
        _classify(low, high, decision_margin)
        for low, high in zip(endpoints.ci_low, endpoints.ci_high)
    ]
    states = set(endpoints.status)
    if "meaningfully_changed" in states:
        family = "meaningfully_changed"
    else:
        family = "equivalent" if states == {"equivalent"} else "inconclusive"
    return EquivalenceResult(family, endpoints.rename_axis("endpoint").reset_index())
