import unittest

from model_acceptance import cohort_regression_checks


class ModelAcceptanceTests(unittest.TestCase):
    def test_general_regression_cannot_be_hidden_by_surveillance_improvement(self):
        parent = {source: {name: {'ap50': .6} for name in ('fire', 'smoke')}
                  for source in ('surveillance', 'general')}
        candidate = {source: {name: {'ap50': .7} for name in ('fire', 'smoke')}
                     for source in ('surveillance', 'general')}
        self.assertTrue(all(cohort_regression_checks(candidate, parent).values()))
        candidate['general']['smoke']['ap50'] = .4
        checks = cohort_regression_checks(candidate, parent)
        self.assertFalse(checks['general_smoke_ap50'])
        self.assertTrue(checks['surveillance_fire_ap50'])


if __name__ == '__main__':
    unittest.main()
