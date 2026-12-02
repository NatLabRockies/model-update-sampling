"""Maintainer command: export only the frame metadata and 321 already-run counties."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research_repo", type=Path)
    root = parser.parse_args().research_repo.resolve()
    sys.path[:0] = [str(root / "src"), str(root / "analysis")]
    from run_pilot_planned_validation import sampled_endpoints
    from sampling.paper_pipeline import load_native_county_production_weights
    from sampling.stratified_validation import assign_probability_strata

    inputs = root / "data" / "fpeam_inputs"
    weights = load_native_county_production_weights(
        inputs / "production_2017_bc1060.csv", inputs / "truck_capacity.csv"
    )
    frame = assign_probability_strata(weights.loc[weights.w1_production.gt(0)])
    tables = root / "outputs/paper_stratified_validation_2026-12-01-pilot/tables"
    pilot = pd.read_csv(tables / "table_pilot_counties.csv", dtype={"county_fips": str})
    draw = pd.read_csv(tables / "table_demonstration_counties.csv", dtype={"county_fips": str})
    ids = set(pilot.county_fips) | set(draw.county_fips)
    assert (len(frame), len(pilot), len(draw), len(ids)) == (2884, 128, 207, 321)
    source = root / "data/sampling/downstream_log_ratio.parquet"
    outcomes = sampled_endpoints(source, frame.loc[frame.county_fips.isin(ids)])
    results = pd.read_csv(tables / "table_demonstration_sample.csv")
    destination = Path(__file__).resolve().parent / "fpeam_data"
    destination.mkdir(exist_ok=True)
    frame[["county_fips", "stratum", "w1_production"]].to_csv(
        destination / "frame.csv", index=False
    )
    outcomes[["county_fips", "endpoint", "county_mean_log_ratio"]].rename(
        columns={"county_mean_log_ratio": "log_ratio"}
    ).to_csv(destination / "outcomes.csv", index=False)
    pilot[["county_fips"]].to_csv(destination / "pilot_ids.csv", index=False)
    draw[["county_fips"]].to_csv(destination / "main_ids.csv", index=False)
    results.to_csv(destination / "reported_results.csv", index=False)
    input_paths = [
        inputs / "production_2017_bc1060.csv",
        inputs / "truck_capacity.csv",
        source,
        tables / "table_pilot_counties.csv",
        tables / "table_demonstration_counties.csv",
        tables / "table_demonstration_sample.csv",
    ]
    manifest = {
        "source_sha256": {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in input_paths
        }
    }
    (destination / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
