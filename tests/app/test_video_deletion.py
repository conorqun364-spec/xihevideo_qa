from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tests.app.test_api import context, client_for, login
from xihevideo_causal_qa.app.repository import AppRepository


def seed(repo, key='one'):
    video = repo.create_video(name=key + '.mp4', storage_key=key + '.mp4', checksum='sha256:'+key, size_bytes=3)
    repo.update_video(video['id'], status='ready')
    repo.save_evidence(video['id'], [dict(id='e-'+key, start_ms=0, end_ms=100, description='frame', thumbnail_key='thumb-'+key)])
    query = repo.create_query(video_id=video['id'], question='What happened?')
    repo.update_query(query['id'], status='succeeded', answer='A scene.')
    job = repo.create_job(video_id=video['id'], kind='query', query_id=query['id'])
    repo.update_job(job['id'], status='completed')
    return video, query, job


def test_delete_hides_entire_video_scope_and_preserves_audit(tmp_path):
    repo = AppRepository(tmp_path/'app.sqlite')
    video, query, job = seed(repo)
    other, _, _ = seed(repo, 'two')
    assert repo.delete_video(video['id']) is True
    assert repo.delete_video(video['id']) is True
    reopened = AppRepository(repo.database_path)
    assert reopened.get_video(video['id']) is None
    assert [v['id'] for v in reopened.list_videos()] == [other['id']]
    assert reopened.list_queries(video['id']) == reopened.list_evidence(video['id']) == reopened.list_jobs(video['id']) == []
    assert reopened.get_query(query['id']) is None
    assert reopened.get_job(job['id']) is None
    assert reopened.get_evidence('e-one') is None
    with closing(repo.connection()) as c:
        assert c.execute('SELECT status FROM app_videos WHERE id=?',(video['id'],)).fetchone()[0] == 'deleted'
        assert c.execute('SELECT COUNT(*) FROM app_queries WHERE id=?',(query['id'],)).fetchone()[0] == 1
    for action in [lambda:repo.create_query(video_id=video['id'],question='New?'),
                   lambda:repo.create_job(video_id=video['id'],kind='analysis'),
                   lambda:repo.update_video(video['id'],status='ready'),
                   lambda:repo.save_evidence(video['id'],[])]:
        with pytest.raises(KeyError): action()


@pytest.mark.parametrize('kind,status', [('analysis','pending'),('analysis','running'),('query','pending'),('query','running')])
def test_busy_video_cannot_be_deleted(tmp_path, kind, status):
    repo=AppRepository(tmp_path/'app.sqlite');video,query,_=seed(repo)
    job=repo.create_job(video_id=video['id'],kind=kind,query_id=query['id'] if kind=='query' else None)
    repo.update_job(job['id'],status=status)
    with pytest.raises(ValueError,match='video_busy'):repo.delete_video(video['id'])
    assert repo.get_video(video['id'])['status']=='ready'


def test_pending_query_blocks_delete_before_job_admission(tmp_path):
    repo=AppRepository(tmp_path/'app.sqlite');video,_,_=seed(repo)
    repo.create_query(video_id=video['id'],question='Queued?')
    with pytest.raises(ValueError,match='video_busy'):repo.delete_video(video['id'])


def test_delete_and_new_job_are_serialized(tmp_path):
    repo=AppRepository(tmp_path/'app.sqlite');video,_,_=seed(repo)
    barrier=Barrier(2)
    def remove():
        barrier.wait()
        try:return ('deleted',repo.delete_video(video['id']))
        except ValueError:return ('busy',False)
    def admit():
        barrier.wait()
        try:return ('job',repo.create_job(video_id=video['id'],kind='analysis'))
        except KeyError:return ('missing',None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(remove);b=pool.submit(admit);results=(a.result(),b.result())
    assert (results[0][0],results[1][0]) in {('deleted','missing'),('busy','job')}


def test_api_delete_is_authenticated_idempotent_and_closes_old_urls(context):
    video,query,job=seed(context.repository)
    context.objects.put(video['storage_key'],b'abc');context.objects.put('thumb-one',b'png')
    with client_for(context) as client:
        path=f"/api/videos/{video['id']}"
        assert client.delete(path).status_code==401
        login(client)
        assert client.delete(path,headers={'Origin':'https://evil.example'}).status_code==403
        assert client.delete(path).status_code==204
        assert client.delete(path).status_code==204
        for url in [path,path+'/media',path+'/evidence',path+'/queries',f"/api/queries/{query['id']}",f"/api/queries/{query['id']}/trace",'/api/artifacts/e-one']:
            assert client.get(url).status_code==404,url
        assert client.post(path+'/analyze').status_code==404
        assert client.post(path+'/queries',json={'question':'Again?'}).status_code==404
        assert client.get('/api/jobs').json()['items']==[]
        assert client.get('/api/videos').json()['items']==[]
        assert client.delete('/api/videos/missing').status_code==404
    assert context.objects.read(video['storage_key'])==b'abc'


def test_api_busy_video_returns_conflict(context):
    video,_,_=seed(context.repository)
    with client_for(context) as client:
        login(client)
        # A pending query before job dispatch also prevents a deletion race.
        context.repository.create_query(video_id=video['id'],question='Pending')
        response=client.delete(f"/api/videos/{video['id']}")
        assert response.status_code==409
        assert response.json()['code']=='video_busy'


def test_delete_wins_between_video_check_and_analysis_admission(context, monkeypatch):
    video,_,_=seed(context.repository)
    with client_for(context) as client:
        login(client)
        original=context.jobs.submit_analysis
        def raced(video_id):
            context.repository.delete_video(video_id)
            return original(video_id)
        monkeypatch.setattr(context.jobs,'submit_analysis',raced)
        response=client.post(f"/api/videos/{video['id']}/analyze")
        assert response.status_code==404


def test_delete_wins_between_video_check_and_question_creation(context, monkeypatch):
    video,_,_=seed(context.repository)
    with client_for(context) as client:
        login(client)
        original=context.repository.create_query
        def raced(**kwargs):
            context.repository.delete_video(kwargs['video_id'])
            return original(**kwargs)
        monkeypatch.setattr(context.repository,'create_query',raced)
        response=client.post(f"/api/videos/{video['id']}/queries",json={'question':'New question?'})
        assert response.status_code==404


def test_workspace_assets_revalidate_after_feature_updates(context):
    with client_for(context) as client:
        for path in ['/', '/static/app.js', '/static/model.js', '/static/api.js', '/static/styles.css']:
            assert 'no-cache' in client.get(path).headers.get('cache-control',''),path
