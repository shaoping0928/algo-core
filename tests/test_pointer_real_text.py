import unittest

from probes.pointer_real_text import PREFIX, full_names, person_windows, score


class RealTextProbeTests(unittest.TestCase):
    def test_selection_does_not_require_name_to_repeat(self):
        start = "。" * PREFIX + "苏轼" + "甲" * 20 + "苏"
        hit, = person_windows(start + "轼", 100, 1)
        miss, = person_windows(start + "辙", 100, 1)
        self.assertEqual(hit[:3], miss[:3])
        self.assertEqual(hit[3][:-1], miss[3][:-1])
        self.assertEqual(hit[1], 100 + len(start))

    def test_name_and_actual_are_not_query_features(self):
        prefix = "甲乙" * (PREFIX // 2)
        samples = [dict(part="names", offset=0, name=name, text=prefix + actual,
                        base="丙", known=[True])
                   for name, actual in [("甲丙", "丙"), ("乙丁", "丁")]]
        rows, _ = score(samples, 4)
        for key in ("nearest", "chosen", "prefix", "sources"):
            self.assertEqual(rows[0][key], rows[1][key])

    def test_exact_recovery_requires_every_character(self):
        rows = [dict(name="曹雪芹", step=i, offset=100+i, actual=letter,
                     chosen=letter, one=letter, nearest=letter, base="操芹"[i], hops=1)
                for i, letter in enumerate("雪芹")]
        counts = full_names(rows)
        self.assertEqual(counts["base"], 0)
        self.assertEqual(counts["chosen"], 1)
