"""The patterns and small readers that turn log lines into numbers."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import summarize as S  # noqa: E402


class ValidationLines(unittest.TestCase):
    def test_checkpoint_line(self):
        m = S.VAL.match("step:1250/1285 val_loss:3.2951 train_time:530877ms step_avg:424.70ms")
        self.assertEqual(m.groups(), ("1250", "1285", "3.2951", "530877"))

    def test_curve_keeps_only_checkpoints(self):
        log = [
            "Resetting Model",
            "step:0/1285 val_loss:10.8306 train_time:51ms step_avg:50.92ms",
            "step:1/1285 train_time:100ms step_avg:100.00ms",
            "step:250/1285 val_loss:4.5917 train_time:58063ms step_avg:232.25ms",
        ]
        self.assertEqual(S.curve(log), [(0, 10.8306, 51), (250, 4.5917, 58063)])

    def test_copy_scores_are_not_checkpoints(self):
        line = "step:1275/1275 val_loss_no_copy:3.280668 val_loss_copy:3.277526 copy_gain:0.003143 copy_fit_ms:1384"
        self.assertIsNone(S.VAL.match(line))


class CopyLines(unittest.TestCase):
    def test_final_format(self):
        line = "step:1275/1275 val_loss_no_copy:3.280668 val_loss_copy:3.277526 copy_gain:0.003143 copy_fit_ms:1384"
        self.assertEqual(S.COPY_FINAL.match(line).groups(), ("1275", "1275", "3.280668", "3.277526", "0.003143", "1384"))

    def test_older_format(self):
        line = "step:1285/1285 copy_mix base:3.279048 mix:3.275974 gain:0.003074 match_ms:194 fit_ms:1478"
        self.assertEqual(S.COPY_DIAG.match(line).groups(), ("1285", "1285", "3.279048", "3.275974", "0.003074", "194", "1478"))

    def test_table_row(self):
        line = ("copy_mix_table step:1290 len:8 dist:>2560 share:0.00028 hit:0.688 lam:0.611 loss:2.7301 "
                "mix:1.7475 gain:0.000272 p_miss:904,0,0,0,0 p_hit:1997,0,0,0,0")
        m = S.TABLE.match(line)
        self.assertEqual(m.groups()[:3], ("1290", "8", ">2560"))
        fields = dict(p.split(":", 1) for p in m.group(4).split())
        self.assertEqual(fields["loss"], "2.7301")
        self.assertEqual(fields["p_hit"], "1997,0,0,0,0")

    def test_table_header_is_skipped(self):
        header = "copy_mix_table step:1290 columns p_miss/p_hit: tokens by model probability of the target, bin edges 0.01,0.1,0.5,0.9"
        self.assertIsNone(S.TABLE.match(header))


class CeilingLines(unittest.TestCase):
    def test_one_shard(self):
        line = "+ corpus of 1 train shard                           1.5%     67.2%    0.008862  0.008905   3.264199"
        self.assertEqual(S.CEILING.match(line).groups(), ("1", "1.5", "67.2", "0.008862", "0.008905", "3.264199"))

    def test_several_shards(self):
        line = "+ corpus of 3 train shards                          2.4%     66.1%    0.016950  0.016997   3.256111"
        self.assertEqual(S.CEILING.match(line).group(1), "3")

    def test_other_rows_do_not_match(self):
        line = "+ the stream's own past, across documents           1.2%     75.2%    0.000244  0.000982   3.273061"
        self.assertIsNone(S.CEILING.match(line))


class Config(unittest.TestCase):
    def test_reads_key_value_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.txt"), "w") as f:
                f.write("commit:  5d49014\narm:     baseline\nseed:    8 (init and mask)\ngpus:    8\n")
            cfg = S.config(d)
        self.assertEqual(cfg["seed"], "8 (init and mask)")
        self.assertEqual(cfg["gpus"], "8")


if __name__ == "__main__":
    unittest.main()
