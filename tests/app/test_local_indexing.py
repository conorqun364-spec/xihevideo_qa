from contextlib import closing
from threading import Event

from tests.app.test_ingestion import real_ingestion
from xihevideo_causal_qa.app.indexing import build_index_runtime
from xihevideo_causal_qa.retrieval.sqlite_store import SQLiteVectorStore


def test_new_video_analysis_publishes_into_real_local_vector_database(real_ingestion,monkeypatch):
    service,repository,objects,models,video,job,old_client,calls=real_ingestion
    monkeypatch.setattr('xihevideo_causal_qa.app.indexing.create_vector_store',
        lambda settings:SQLiteVectorStore(settings.data_dir/'vectors.sqlite3'))
    result=service.analyze(video['id'],job['id'],Event())
    assert result['status']=='ready',result
    assert result['metadata']['vector_backend']=='sqlite'
    assert old_client.calls==[]
    with closing(repository.connection()) as connection:
        runtime,_=build_index_runtime(connection,objects,models,service.settings,
            contract=result['metadata']['encoder_contract'])
        try:
            report=runtime.reconcile_generation(result['metadata']['index_generation'])
            assert report.healthy,report
            assert report.row_count==len(result['evidence'])
        finally:
            runtime.store.close()
