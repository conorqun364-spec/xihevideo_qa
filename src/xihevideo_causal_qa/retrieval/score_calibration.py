from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CalibrationContract:
    contract_id: str
    metric: str
    raw_min: float = 0.0
    raw_max: float = 1.0

    def __post_init__(self):
        if not self.contract_id or self.metric not in ('cosine', 'inner_product', 'l2'):
            raise ValueError('unknown calibration contract')
        if not all(math.isfinite(v) for v in (self.raw_min, self.raw_max)) or self.raw_max <= self.raw_min:
            raise ValueError('invalid calibration range')
        if self.metric == 'l2' and self.raw_min < 0:
            raise ValueError('negative distance range')


def calibrate_score(raw_score: float, contract: CalibrationContract, *, metric=None, similarity_contract_id=None) -> float:
    if not isinstance(contract, CalibrationContract) or not math.isfinite(raw_score):
        raise ValueError('calibration contract and score are required')
    if (metric is not None and metric != contract.metric) or (similarity_contract_id is not None and similarity_contract_id != contract.contract_id):
        raise ValueError('score calibration contract mismatch')
    if contract.metric in ('cosine', 'inner_product'):
        if contract.raw_max <= contract.raw_min:
            raise ValueError('invalid similarity calibration range')
        return max(0.0, min(1.0, (raw_score - contract.raw_min) / (contract.raw_max - contract.raw_min)))
    if contract.metric == 'l2':
        if raw_score < 0 or contract.raw_max <= contract.raw_min:
            raise ValueError('invalid L2 distance')
        return max(0.0, min(1.0, 1.0 - (raw_score - contract.raw_min) / (contract.raw_max - contract.raw_min)))
    raise ValueError('unsupported similarity metric')


def default_calibration(encoder_contract):
    if encoder_contract.metric == 'cosine' or (encoder_contract.metric == 'inner_product' and encoder_contract.normalization == 'l2'):
        return CalibrationContract(encoder_contract.similarity_contract_id, encoder_contract.metric, -1, 1)
    if encoder_contract.metric == 'l2' and encoder_contract.normalization == 'l2':
        # Milvus returns squared Euclidean distance, bounded by 4 for unit vectors.
        return CalibrationContract(encoder_contract.similarity_contract_id, 'l2', 0, 4)
    raise ValueError('explicit calibration required for unbounded encoder metric')
