import importlib.util
from contextlib import closing
from threading import Event

import pytest

from tests.app.test_query_service import fixture
from xihevideo_causal_qa.storage.index_repository import IndexRepository
from xihevideo_causal_qa.retrieval.sqlite_store import SQLiteVectorStore


def reindex(fixture, monkeypatch):
    assert importlib.util.find_spec('xihevideo_causal_qa.app.local_reindex'), 'local reindex command missing'
    from xihevideo_causal_qa.app.local_reindex import rebuild_video_index
    monkeypatch.setattr('xihevideo_causal_qa.app.indexing.create_vector_store',
        lambda settings:SQLiteVectorStore(settings.data_dir/'vectors.sqlite3'))
    return rebuild_video_index(fixture.video['id'],fixture.settings,fixture.repository,fixture.objects,fixture.models)


def test_reindex_ready_video_without_original_vector_server(fixture, monkeypatch):
    f=fixture
    f.client.fail='search'
    old=f.repository.get_video(f.video['id'])
    evidence=f.repository.list_evidence(f.video['id'])
    result=reindex(f,monkeypatch)
    assert result['status']=='ready'
    video=f.repository.get_video(f.video['id'])
    assert video['metadata']['index_generation']!=old['metadata']['index_generation']
    assert video['metadata']['vector_backend']=='sqlite'
    assert f.repository.list_evidence(f.video['id'])==evidence
    count=len(f.models.calls)
    assert reindex(f,monkeypatch)['status']=='already_ready'
    assert len(f.models.calls)==count
    with closing(f.repository.connection()) as conn:
        index=IndexRepository(conn)
        assert index.get_published_revision(old['metadata']['base_index_revision'])
        assert index.get_active(f.scope).base_index_revision==video['metadata']['base_index_revision']


def test_failed_rebuild_keeps_old_pointer_and_video_read_model(fixture,monkeypatch):
    old=fixture.repository.get_video(fixture.video['id'])
    monkeypatch.setattr(fixture.models,'embed',lambda texts: [[float('nan'),0.,0.]])
    with pytest.raises(Exception):
        reindex(fixture,monkeypatch)
    assert fixture.repository.get_video(fixture.video['id'])==old
    with closing(fixture.repository.connection()) as conn:
        assert IndexRepository(conn).get_active(fixture.scope).base_index_revision==old['metadata']['base_index_revision']


def test_resume_after_publication_before_app_metadata_update(fixture,monkeypatch):
    old=fixture.repository.get_video(fixture.video['id'])['metadata']
    reindex(fixture,monkeypatch)
    published=fixture.repository.get_video(fixture.video['id'])['metadata']
    fixture.repository.update_video(fixture.video['id'],metadata=old)
    count=len(fixture.models.calls)
    assert reindex(fixture,monkeypatch)['status']=='ready'
    assert len(fixture.models.calls)==count
    assert fixture.repository.get_video(fixture.video['id'])['metadata']==published


def test_real_query_workflow_uses_local_vectors_after_migration(fixture,monkeypatch):
    reindex(fixture,monkeypatch)
    fixture.models.embedding_policy='use_embedding'
    before=len(fixture.client.calls)
    answer=fixture.service.answer(fixture.query['id'],Event())
    assert answer['status']=='succeeded',answer
    assert answer['citations']
    assert len(fixture.client.calls)==before
    assert any(task=='embed' for task,_ in fixture.models.calls)


def test_active_jobs_prevent_migration_without_changing_index(fixture,monkeypatch):
    old=fixture.repository.get_video(fixture.video['id'])
    fixture.repository.create_job(video_id=fixture.video['id'],kind='analysis')
    with pytest.raises(RuntimeError,match='active jobs'):
        reindex(fixture,monkeypatch)
    assert fixture.repository.get_video(fixture.video['id'])==old
