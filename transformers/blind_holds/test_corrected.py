import unittest
import numpy as np

from run_blind_holds import select_groups
from run_support_restricted import support_restricted_groups
from run_corrected import proj_rows


class EligibilityRegressionTests(unittest.TestCase):
    def setUp(self):
        # Layer 0 is earlier than all lesions, layer 1 equals first lesion.
        # Both contain hypothetical stronger negative heads excluded by the new rule.
        self.clean = np.array([
            [0, -11, -10, -9, -8, -7],
            [4, -6, -5, -4, -3, -2],
            [3, -0.50, -0.31, -0.29, -0.43, 0.2],
            [2, -0.42, -0.38, -0.22, 0, 0.6],
        ])

    def _validate(self, select):
        group, meta = select(self.clean)
        self.assertEqual(group['A'], [(1, 0), (2, 0), (3, 0)])
        self.assertEqual(group['suppressor'], [(2, 1), (2, 4)] if select is select_groups
                         else [(2, 1), (3, 1)])
        self.assertTrue(all(h[0]>1 for key,values in group.items() if key!='A' for h in values))
        for choice in meta['heads']:
            self.assertGreater(choice['layer'], 1)
        return group, meta

    def test_primary_strictly_later(self):
        group, meta = self._validate(select_groups)
        self.assertFalse(meta['strict_common_support'])
        self.assertEqual(meta['strict_matched_count'],0)
        self.assertIsNone(meta['heads'][0]['matched_control'])

    def test_support_restricted_strictly_later_and_unique(self):
        group, meta = self._validate(support_restricted_groups)
        self.assertTrue(meta['strict_common_support'])
        self.assertEqual(group['strict_control'], [(2, 4), (3, 2)])
        all_heads = [h for key in ('A','suppressor','strict_control') for h in group[key]]
        self.assertEqual(len(all_heads), len(set(all_heads)))

    def test_shared_eval_handles_rename_cleanly(self):
        row=dict(prompt_id=0,score_clean=1.,score_lesion=.5, effect_primary_suppressor=.2,
                 score_primary_suppressor_held=.3,effect_support_strict_control=.1,
                 score_support_strict_control_held=.4)
        out=proj_rows([row],{'primary_suppressor':'suppressor'})[0]
        self.assertEqual(out,dict(prompt_id=0,score_clean=1.,score_lesion=.5,
                                  effect_suppressor=.2,score_suppressor_held=.3))


if __name__=='__main__':
    unittest.main()
