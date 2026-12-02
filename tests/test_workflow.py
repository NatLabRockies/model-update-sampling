import unittest

import numpy as np
import pandas as pd

from model_update_sampling import design_pilot, evaluate_equivalence, plan_study


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {"site": [f"S{i:02d}" for i in range(20)], "region": ["a"] * 10 + ["b"] * 10}
        )
        self.pilot = design_pilot(self.frame, id_col="site", strata="region", seed=7)

    def outcomes(self, ids, effects):
        return pd.DataFrame(
            [(unit, endpoint, value) for unit in ids for endpoint, value in effects.items()],
            columns=["site", "endpoint", "log_ratio"],
        )

    def test_workflow_preserves_ids_and_uses_full_frame(self):
        self.assertEqual(len(self.pilot.ids), 8)
        study = plan_study(self.pilot, self.outcomes(self.pilot.ids, {"a": 0, "b": -0.1}), seed=8)
        self.assertEqual(len(study.ids), 4)
        self.assertEqual(len(study.evaluation_ids), len(set(study.ids) | set(self.pilot.ids)))
        result = evaluate_equivalence(study, self.outcomes(study.ids, {"a": 0, "b": -0.1}))
        self.assertEqual(result.family_status, "meaningfully_changed")
        self.assertEqual(result.endpoints.set_index("endpoint").loc["a", "status"], "equivalent")

    def test_rejects_missing_duplicate_and_nonfinite_results(self):
        pilot_results = self.outcomes(self.pilot.ids, {"a": 0, "b": 0})
        for bad in (
            pilot_results.iloc[1:],
            pd.concat([pilot_results, pilot_results.iloc[:1]]),
            pilot_results.assign(log_ratio=np.inf),
        ):
            with self.assertRaises(ValueError):
                plan_study(self.pilot, bad, seed=8)

    def test_weighted_estimate_and_exact_boundary(self):
        frame = pd.DataFrame({"site": [10, 20], "weight": [1, 3]})
        pilot = design_pilot(frame, id_col="site", weight_col="weight", seed=7)
        observations = pd.DataFrame(
            {"site": [10, 20], "endpoint": ["x", "x"], "log_ratio": [0, 0.04]}
        )
        study = plan_study(pilot, observations, seed=8)
        result = evaluate_equivalence(study, observations)
        self.assertAlmostEqual(result.endpoints.iloc[0].mean_log_ratio, 0.03)
        self.assertEqual(result.endpoints.iloc[0].standard_error, 0)
        result = evaluate_equivalence(study, observations.assign(log_ratio=np.log1p(0.05)))
        self.assertEqual(result.family_status, "inconclusive")

    def test_limits_fail_instead_of_silently_using_imprecise_design(self):
        outcomes = self.outcomes(self.pilot.ids, {"a": 0})
        outcomes["log_ratio"] = np.linspace(-0.5, 0.5, len(outcomes))
        with self.assertRaisesRegex(ValueError, "budget"):
            plan_study(self.pilot, outcomes, seed=8, max_units=4, target_half_width=0.001)

    def test_singleton_stratum_is_a_certainty_unit(self):
        frame = self.frame.assign(region=["single"] + ["other"] * 19)
        pilot = design_pilot(frame, id_col="site", strata="region", seed=7)
        study = plan_study(pilot, self.outcomes(pilot.ids, {"a": 0}), seed=8)
        self.assertIn("S00", study.ids)
        self.assertEqual(
            evaluate_equivalence(study, self.outcomes(study.ids, {"a": 0})).family_status,
            "equivalent",
        )


if __name__ == "__main__":
    unittest.main()
