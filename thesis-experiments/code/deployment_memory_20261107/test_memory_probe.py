"""Local stdlib checks for gates that prevent misleading or incomplete results."""
import unittest
from memory_probe import fields, growth_problem, repetition_gate


class MemoryGates(unittest.TestCase):
    def receipt(self, round_index, **kwargs):
        return dict(status='passed', arm='a', round=round_index,
                    lifetime_peak_rss_KiB=kwargs.get('peak', 400000),
                    streaming_peak_rss_KiB=kwargs.get('stream', 300000),
                    growth_flag=kwargs.get('growth', False))

    def test_proc_status_units_and_missing_fields(self):
        self.assertEqual(fields('Name:\tpython\nVmRSS:\t1234 kB\nVmHWM: 1500 kB\nThreads: 4\n'),
                         {'VmRSS': 1234, 'VmHWM': 1500})
        self.assertEqual(fields('State: Z (zombie)\n'), {})

    def test_growth_requires_absolute_and_relative_threshold(self):
        self.assertFalse(growth_problem([100000, 120000, 125000]))
        self.assertFalse(growth_problem([1000000, 1010000, 1040000]))
        self.assertTrue(growth_problem([200000, 220000, 240000]))
        self.assertFalse(growth_problem([200000, 250000, 200000]))

    def test_missing_or_duplicate_rounds_block(self):
        self.assertFalse(repetition_gate([])['passed'])
        self.assertFalse(repetition_gate([self.receipt(0), self.receipt(1)])['passed'])
        self.assertFalse(repetition_gate([self.receipt(0), self.receipt(0), self.receipt(2)])['passed'])

    def test_repeatability_and_worker_failures_block(self):
        good = [self.receipt(i) for i in range(3)]
        self.assertTrue(repetition_gate(good)['passed'])
        self.assertFalse(repetition_gate([*good[:2], self.receipt(2, peak=450000)])['passed'])
        self.assertFalse(repetition_gate([*good[:2], self.receipt(2, stream=340000)])['passed'])
        self.assertFalse(repetition_gate([*good[:2], self.receipt(2, growth=True)])['passed'])
        bad = self.receipt(2)
        bad['status'] = 'failed'
        self.assertFalse(repetition_gate([*good[:2], bad])['passed'])


if __name__ == '__main__':
    unittest.main()
