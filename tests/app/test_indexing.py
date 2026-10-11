from types import SimpleNamespace

import pytest


def test_remote_text_encoder_decodes_evidence_and_preserves_query_text():
    from xihevideo_causal_qa.app.indexing import TextEmbeddingProvider
    from xihevideo_causal_qa.retrieval.encoders import EncoderContract

    seen = []
    models = SimpleNamespace(embed=lambda texts: seen.extend(texts) or [[1.0, 2.0]])
    provider = TextEmbeddingProvider(models)
    contract = EncoderContract('asr_text', 'real-embed', '1', 2, 'l2', 'cosine', 'text-v1', ('text',))
    assert provider.encode('braking', role='query', contract=contract) == [1.0, 2.0]
    assert provider.encode(b'visible brake light', role='evidence', contract=contract) == [1.0, 2.0]
    assert seen == ['braking', 'visible brake light']


def test_remote_text_encoder_refuses_image_bytes_and_empty_embedding():
    from xihevideo_causal_qa.app.indexing import TextEmbeddingProvider
    provider = TextEmbeddingProvider(SimpleNamespace(embed=lambda texts: []))
    with pytest.raises(ValueError):
        provider.encode(b'\xff\xd8', role='evidence', contract=None)
    with pytest.raises(ValueError):
        provider.encode('hello', role='query', contract=None)


def test_discover_encoder_requires_finite_nonzero_embedding():
    from xihevideo_causal_qa.app.indexing import discover_text_contract
    settings = SimpleNamespace(embedding_model='embed-real')
    contract = discover_text_contract(SimpleNamespace(embed=lambda texts: [[0.1, 0.9]]), settings)
    assert contract.dimension == 2
    assert contract.model_id == 'embed-real'
    assert contract.channel == 'semantic_text'
    with pytest.raises(ValueError):
        discover_text_contract(SimpleNamespace(embed=lambda texts: [[float('nan')]]), settings)
