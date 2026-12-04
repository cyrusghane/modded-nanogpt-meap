"""Pins every number the README quotes to the logs in this folder."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import summarize as S  # noqa: E402


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = S.build()

    def test_a_step_is_worth_about_an_eighth_of_a_millinat(self):
        rate = self.s["exchange_rate"]
        self.assertEqual((rate["n_1375"], rate["n_1390"]), (10, 5))
        self.assertAlmostEqual(rate["millinats_per_step"], 0.131, places=3)
        self.assertAlmostEqual(rate["steps_per_millinat"], 7.6, places=1)

    def test_upstream_runs_spread_by_about_two_millinats(self):
        rate = self.s["exchange_rate"]
        self.assertAlmostEqual(rate["sd_1375_millinats"], 2.5, delta=0.1)
        self.assertAlmostEqual(rate["sd_1390_millinats"], 2.0, delta=0.1)

    def test_masking_loses_in_every_pair(self):
        m = self.s["masking"]
        gains = [p["gain_millinats"] for p in m["pairs"]]
        for got, want in zip(gains, (-14.2, -15.4, -14.7)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(m["mean_gain_millinats"], -14.77, places=2)

    def test_masking_costs_about_112_steps(self):
        steps = -self.s["masking"]["mean_gain_millinats"] / self.s["exchange_rate"]["millinats_per_step"]
        self.assertAlmostEqual(steps, 112.4, delta=0.5)

    def test_the_gap_shrinks_but_never_closes(self):
        gap = [g for _, g in self.s["masking"]["mean_gap_by_step"]]
        self.assertTrue(all(g > 0 for g in gap))
        self.assertGreater(gap[0], 4 * gap[-1])

    def test_the_mask_fades_linearly_to_zero(self):
        ratio = dict(self.s["masking"]["mask_ratio_by_step"])
        self.assertAlmostEqual(ratio[250], 0.15 * (1 - 250 / 1285), places=12)
        self.assertEqual(ratio[1285], 0.0)

    def test_noise_between_identical_runs(self):
        m = self.s["masking"]
        self.assertEqual([round(r["diff_millinats"], 6) for r in m["replicates"]], [3.0, 0.2])
        self.assertAlmostEqual(m["single_run_sd_millinats"], 1.50, places=2)
        self.assertAlmostEqual(m["paired_difference_sd_millinats"], 2.13, places=2)

    def test_identical_runs_start_identical_and_drift(self):
        for r in self.s["masking"]["replicates"]:
            steps = [st for st, _ in r["diff_by_step"]]
            self.assertEqual(steps, [0, 250, 500, 750, 1000, 1250, 1285])
            self.assertEqual(r["diff_by_step"][0][1], 0.0)
            self.assertAlmostEqual(r["diff_by_step"][-1][1], r["diff_millinats"], places=9)
            self.assertGreater(max(d for _, d in r["diff_by_step"]), 3.0)

    def test_small_training_side_effects_need_many_pairs(self):
        need = {n["effect_millinats"]: n["pairs"] for n in self.s["masking"]["pairs_needed"]}
        self.assertEqual(need, {1: 36, 2: 9, 3: 4, 5: 2})

    def test_copying_gains_in_all_nine_runs(self):
        runs = self.s["copy"]["runs"]
        self.assertEqual(len(runs), 9)
        for r in runs:
            self.assertTrue(3.06 < r["gain_millinats"] < 3.17, r["tag"])
            self.assertAlmostEqual(r["gain_millinats"], S.mn(r["model_alone"] - r["with_copy"]), delta=0.002)
        self.assertAlmostEqual(self.s["copy"]["mean_gain_millinats"], 3.116, places=3)
        self.assertEqual(sorted(r["gpus"] for r in runs), [1] * 8 + [8])

    def test_copying_nets_about_21_steps(self):
        one = next(r for r in self.s["copy"]["runs"] if r["tag"] == "baseline_p0.0-0.0_seed4_copymix")
        net = one["gain_millinats"] / self.s["exchange_rate"]["millinats_per_step"] - one["fit_cost_steps"]
        self.assertAlmostEqual(net, 21, delta=1)

    def test_a_shorter_run_clears_the_target_only_with_copying(self):
        cut = self.s["copy"]["shorter_run_test"]
        self.assertEqual(cut["n"], 6)
        self.assertLess(cut["with_copy"]["mean"], S.TARGET)
        self.assertGreater(cut["model_alone"]["mean"], S.TARGET)
        self.assertLess(cut["with_copy"]["p_one_sided"], 1e-4)
        self.assertGreater(cut["model_alone"]["p_one_sided"], 0.5)

    def test_most_of_the_gain_sits_past_the_attention_window(self):
        t = self.s["copy_table"]
        self.assertEqual(t["tokens"], 10485760)
        by = {d["where"]: d for d in t["by_distance"]}
        self.assertAlmostEqual(sum(d["token_share_pct"] for d in t["by_distance"]), 100.0, places=6)
        self.assertAlmostEqual(sum(d["gain_share_pct"] for d in t["by_distance"]), 100.0, places=6)
        self.assertAlmostEqual(by["past 2,560 back"]["token_share_pct"], 1.56, places=2)
        self.assertAlmostEqual(by["past 2,560 back"]["gain_share_pct"], 78.7, delta=0.1)
        self.assertEqual(by["no repeat"]["gain_millinats"], 0.0)

    def test_the_model_copies_in_view_and_not_out_of_view(self):
        rows = self.s["copy_table"]["by_repeat_length"]
        self.assertEqual([r["len"] for r in rows], [1, 2, 3, 4, 6, 8, 12, 16, 24, 32])
        self.assertLess(rows[-1]["in_view_model"], 0.6)
        self.assertGreater(rows[0]["in_view_model"], 3.5)
        self.assertTrue(all(r["out_of_view_model"] > 2.5 for r in rows))
        self.assertLess(rows[-1]["out_of_view_copy"], 0.5)

    def test_lookup_grows_with_every_shard(self):
        look = self.s["lookup"]
        self.assertEqual([r["shards"] for r in look], [1, 2, 3, 4, 6, 8])
        gains = [r["gain_millinats"] for r in look]
        self.assertEqual(gains, sorted(gains))
        self.assertAlmostEqual(gains[2], 16.95, places=3)

    def test_lookup_gain_follows_a_power_law(self):
        fit = self.s["lookup_fit"]
        self.assertAlmostEqual(fit["exponent"], 0.67, delta=0.02)
        self.assertGreater(fit["r2_power_law"], 0.98)
        self.assertGreater(fit["r2_power_law"], fit["r2_log_line"])

    def test_log_line_matches_the_offline_report(self):
        # The offline report prints its own straight-line fit: 0.008782 nats per doubling.
        self.assertAlmostEqual(self.s["lookup_fit"]["per_doubling_millinats"], 8.78, delta=0.02)

    def test_summary_json_is_current(self):
        with open(os.path.join(S.HERE, "summary.json")) as f:
            self.assertEqual(f.read(), S.dumps(self.s))


if __name__ == "__main__":
    unittest.main()
