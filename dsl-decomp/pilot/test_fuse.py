import unittest
if __package__:
    from .fuse import combine, read_list
else:
    from fuse import combine, read_list


class FusionTest(unittest.TestCase):
    def test_shared_hit_can_beat_a_single_top_hit(self):
        systems = {r['system']: r for r in combine([['exact', 20], ['both', 1]],
                                                  [['other', 10], ['both', 1]])}
        self.assertEqual(systems['rrf']['ranked'][0], 'both')
        self.assertEqual(systems['minmax']['ranked'][0], 'exact')

    def test_budget(self):
        rows = combine([['a', 3], ['b', 2], ['c', 1]], [['a', 1]], cap=4, k=1)
        self.assertEqual(rows[0]['candidates'], ['a', 'b', 'c'])
        for r in rows[4:]:
            self.assertEqual(r['candidates'], ['a', 'b'])
        self.assertEqual(combine([], [])[-1]['ranked'], [])

    def test_invalid(self):
        for bad in ([['a', 1], ['a', 1]], [['a', 1], ['b', 3]], [['c', float("nan")]]):
            with self.assertRaises(ValueError):
                read_list(bad, "test")
