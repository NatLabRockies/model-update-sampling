# Model update sampling

Compare two versions of a model without evaluating every unit. Start with a
dataframe containing one row per eligible unit and a unique ID. Optionally
include a stratum label and a positive application weight known for every unit.
The package does not infer strata from model outputs or choose scientific margins.

## Install and use

From this repository, in a Python environment:

```bash
python -m pip install .
```

```python
from model_update_sampling import design_pilot, plan_study, evaluate_equivalence

pilot = design_pilot(frame, id_col="site_id", strata="region", weight_col="weight", seed=10)
pilot_outcomes = run_both_models(pilot.ids)  # supply your own model runner

study = plan_study(pilot, pilot_outcomes, margin=0.05, alpha=0.05, seed=20)
new_outcomes = run_both_models(study.additional_ids)
main_outcomes = pd.concat([pilot_outcomes, new_outcomes], ignore_index=True)
main_outcomes = main_outcomes[main_outcomes.site_id.isin(study.ids)]

result = evaluate_equivalence(study, main_outcomes)
print(result.family_status)
print(result.endpoints)
```

Import pandas as `pd` and create `frame` and `run_both_models` for your study.
Both outcome dataframes must have one row per selected ID and endpoint, with
columns `site_id` (or your chosen ID column), `endpoint`, and `log_ratio`.
Use the natural logarithm of the new output divided by the old output, for
positive paired outputs. When conditions such as months repeat within a unit,
use the mean of the paired log ratios over the same prespecified conditions.
Provide every prespecified endpoint for every selected unit; no missing or
duplicate rows are accepted.

- `design_pilot` draws four units per stratum by default. Smaller strata are
  fully sampled. Omit `strata` and `weight_col` for one stratum and equal weights.
- `plan_study` selects the smallest main sample projected to meet every
  precision target. By default the target for each endpoint is the distance
  from the pilot estimate to the nearer equivalence bound. It also accepts an
  explicit log-scale `target_half_width` (a number or a mapping by endpoint) and
  an optional `max_units` cap **on the main draw**. It errors if no candidate
  meets the targets under the cap. Pilot precision projections are not
  guarantees of a conclusive result.
- The main draw is a separate draw from the **full** frame, including pilot
  units. `study.ids` identifies the analysis sample. `study.additional_ids`
  lists the units that still need runs, and `study.evaluation_ids` is the union
  of both draws. Retain outputs for overlapping units, but never pool pilot-only
  observations into the main estimate.
- `evaluate_equivalence` uses the known frame weight total, stratified sampling
  variance with the finite-population correction, and Bonferroni-adjusted TOST
  intervals on the log-ratio scale. It reports **equivalent** only if every
  interval lies strictly inside its bounds, **meaningfully changed** if any
  interval lies wholly beyond a bound, and **inconclusive** otherwise. An
  optional `margin` evaluates a prespecified sensitivity margin on the same
  fixed sample.

The package uses SciPy's Student t quantile with the study's design-based
standard errors and degrees of freedom.

## Notebooks and checks

```bash
python -m pip install ".[examples]"
./test_repo.sh
```

1. [Minimal](examples/01_minimal.ipynb): one endpoint and equal weights.
2. [Weighted and stratified](examples/02_weighted_stratified.ipynb): multiple
   endpoints and months, explicit precision targets, and a main-sample cap.
3. [FPEAM reproduction](examples/03_fpeam_reproduction.ipynb): verifies the
   paper's pilot and main IDs and reproduces the fixed-sample
   estimates, intervals, and decisions at both margins. It does not reproduce
   raw MOVES runs or the paper's repeated-sample validation. The supplied
   fixture contains the frame plus paired outcomes only for the evaluated
   counties; archived results are loaded afterward for verification.

See [fixture provenance](examples/fpeam_data/provenance.json) for source hashes.
Maintainers can regenerate the fixture from the article repository and its
pilot-planned run with `python examples/export_fpeam_fixture.py /path/to/moves-comparison`
using the article's environment. The notebooks and installed package do not
require that repository.

Code is released under the [MIT License](LICENSE). See [third-party
notices](THIRD_PARTY_NOTICES.md) for the sources underlying the FPEAM fixture.
