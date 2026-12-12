"""Require each existing source/class to retain its validation AP50."""
import math


def cohort_regression_checks(candidate, parent, tolerance=.02):
    checks = {}
    for source in ('surveillance', 'general'):
        for name in ('fire', 'smoke'):
            current = candidate[source][name]['ap50']
            previous = parent[source][name]['ap50']
            if not math.isfinite(current) or not math.isfinite(previous):
                raise ValueError('Finite AP50 is required for every original source/class')
            checks[f'{source}_{name}_ap50'] = current >= previous - tolerance
    return checks
