import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from tests.indexing.vector_support import setup_index, build
from xihevideo_causal_qa.retrieval.composition import VectorIndexRuntime
from xihevideo_causal_qa.storage.index_repository import IndexRepository


def test_independent_connections_cannot_both_win_publication_cas(tmp_path):
    path = str(tmp_path / 'index-cas.sqlite')
    f = setup_index(path)
    build(f)
    for i in (2,3):
        assert f.runtime.index_evidence_revision(f.scope,('evidence-0',),f.contract,
            generation=f'g{i}',base_index_revision=f'b{i}').status == 'ready'
    barrier = Barrier(2)
    def publish(i):
        connection = sqlite3.connect(path,timeout=10)
        connection.execute('PRAGMA foreign_keys=ON')
        try:
            runtime = VectorIndexRuntime(IndexRepository(connection),f.store,f.encoders,f.objects,
                f.artifacts.__getitem__,f.root)
            barrier.wait(timeout=5)
            return runtime.publish_base_index_revision((f'g{i}',),'base-1')
        finally:
            connection.close()
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(executor.map(publish,(2,3)))
    assert sum(result.published for result in results) == 1
    assert next(result for result in results if not result.published).error_code.value == 'cas_conflict'
    assert f.repository.get_active(f.scope).base_index_revision in ('b2','b3')
    assert len(f.client.rows) == 3


def test_restore_survives_process_recomposition_with_live_revalidation(tmp_path):
    path = str(tmp_path/'restore.sqlite')
    f = setup_index(path)
    build(f)
    build(f,'generation-2','base-2','base-1')
    f.connection.close()
    connection = sqlite3.connect(path)
    runtime = VectorIndexRuntime(IndexRepository(connection),f.store,f.encoders,f.objects,
        f.artifacts.__getitem__,f.root)
    result = runtime.restore_base_index_revision('base-1','base-2')
    assert result.published
    assert runtime.for_snapshot(f.snapshot).search_video_embeddings(f.snapshot,f.policy).candidates
    assert connection.execute('SELECT COUNT(*) FROM index_publication_history').fetchone()[0] == 3
    connection.close()
