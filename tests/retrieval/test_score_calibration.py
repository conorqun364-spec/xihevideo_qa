import math

import pytest

from xihevideo_causal_qa.retrieval.score_calibration import CalibrationContract, calibrate_score


@pytest.mark.parametrize('metric,bounds,raw,expected', [
    ('cosine', (-1, 1), -1, 0), ('cosine', (-1, 1), 0, 0.5),
    ('inner_product', (-3, 3), 1.5, 0.75), ('l2', (0, 10), 2, 0.8),
])
def test_metric_bound_calibration(metric, bounds, raw, expected):
    contract = CalibrationContract('clip-v1', metric, *bounds)
    assert calibrate_score(raw, contract, metric=metric, similarity_contract_id='clip-v1') == expected


@pytest.mark.parametrize('metric,contract_id,score', [('l2','clip-v1',0.5), ('cosine','wrong',0.5), ('cosine','clip-v1',math.nan)])
def test_incompatible_or_nonfinite_calibration_fails_closed(metric, contract_id, score):
    with pytest.raises(ValueError):
        calibrate_score(score, CalibrationContract('clip-v1','cosine',-1,1), metric=metric, similarity_contract_id=contract_id)


def test_invalid_calibration_range_rejected_at_boundary():
    with pytest.raises(ValueError):
        CalibrationContract('invalid', 'inner_product', 1, 1)
