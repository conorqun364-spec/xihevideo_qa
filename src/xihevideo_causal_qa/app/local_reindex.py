"""Rebuild existing evidence in the local vector store without contacting Milvus."""
from __future__ import annotations

from contextlib import closing
import json
import hashlib
from datetime import datetime, timezone

from xihevideo_causal_qa.app.indexing import build_index_runtime
from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.services.revision_contracts import ScopeContext, validate_revision_scope
from xihevideo_causal_qa.storage.media_repository import MediaRepository


def rebuild_video_index(video_id, settings, repository, objects, models):
    if getattr(settings,'vector_backend','sqlite') != 'sqlite':
        raise ValueError('local reindex requires sqlite backend')
    video = repository.get_video(video_id)
    if video is None or video['status'] != 'ready':
        raise ValueError('local reindex requires an analyzed ready video')
    if any(job['status'] in {'pending','running'} for job in repository.list_jobs()):
        raise RuntimeError('wait for active jobs before rebuilding local indexes')
    metadata = video['metadata']
    scope = ScopeContext(**metadata['scope'])
    if (scope.video_id,scope.revision_id,scope.source_checksum)!=(video_id,video['revision_id'],video['checksum']):
        raise ValueError('video source scope mismatch')
    with closing(repository.connection()) as connection:
        runtime, contract = build_index_runtime(connection,objects,models,settings,contract=metadata['encoder_contract'])
        try:
            media = MediaRepository(connection,storage_checksum_reader=lambda key:
                'sha256:'+hashlib.sha256(objects.read(key)).hexdigest())
            media.get_revision(scope)
            if media.get_revision_metadata(scope.revision_id).status.value != 'active':
                raise ValueError('source revision is not active')
            index = runtime.repository
            old = index.get_generation(metadata['index_generation'])
            validate_revision_scope(scope,old.scope)
            if old.contract != contract or old.base_index_revision != metadata['base_index_revision']:
                raise ValueError('published index contract mismatch')
            active = index.get_active(scope)
            if active is None:
                raise ValueError('published source index is missing')
            if runtime.reconcile_generation(old.generation_id).healthy:
                return dict(video_id=video_id,status='already_ready',generation=old.generation_id,
                            vector_count=len(old.evidence_ids))
            # Stable per physical store and predecessor: a crash after publish
            # can repair the application pointer without rebuilding or rewriting history.
            identity = sha256_digest((runtime.store.identity,old.generation_id,old.base_index_revision)).split(':')[1]
            generation, base = 'local-'+identity, 'local-base-'+identity
            if active.base_index_revision not in {old.base_index_revision,base}:
                raise ValueError('active index changed during local rebuild')
            built = runtime.index_evidence_revision(scope,old.evidence_ids,contract,
                generation=generation,base_index_revision=base)
            if built.status!='ready':
                raise RuntimeError('local_index_build_failed')
            if active.base_index_revision != base:
                published = runtime.publish_base_index_revision((generation,),old.base_index_revision)
                if not published.published:
                    raise RuntimeError('local_index_publish_conflict')
            updated = dict(metadata,index_generation=generation,base_index_revision=base,vector_backend='sqlite')
            # Guard the read-model update against a simultaneous video revision
            # or metadata change. A failed CAS is recoverable on the next run.
            with connection:
                connection.execute('BEGIN IMMEDIATE')
                current = connection.execute('SELECT metadata,status,revision_id,checksum FROM app_videos WHERE id=?',
                    (video_id,)).fetchone()
                if current is None or current[1:]!=('ready',scope.revision_id,scope.source_checksum) or json.loads(current[0])!=metadata:
                    raise RuntimeError('video_changed_during_local_rebuild')
                if index.get_active(scope).base_index_revision != base:
                    raise RuntimeError('local_index_publish_conflict')
                connection.execute('UPDATE app_videos SET metadata=?,updated_at=? WHERE id=?',
                    (canonical_json(updated),datetime.now(timezone.utc).isoformat(),video_id))
            return dict(video_id=video_id,status='ready',generation=generation,vector_count=len(old.evidence_ids))
        finally:
            runtime.store.client.close()


def run_local_reindex(settings, video_id=None):
    from xihevideo_causal_qa.app.repository import AppRepository
    from xihevideo_causal_qa.app.providers import ModelClient
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore

    repository = AppRepository(settings.database_path or settings.data_dir/'application.sqlite3',
                               database_url=settings.database_url)
    if settings.object_store!='filesystem':
        from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
        from xihevideo_causal_qa.storage.s3_store import S3ObjectStore
        objects = CachedObjectStore(settings.objects_dir or settings.data_dir/'objects', S3ObjectStore(
            endpoint=settings.s3_endpoint or None,bucket=settings.s3_bucket or None,
            access_key_id=settings.s3_access_key_id or None,secret_access_key=settings.s3_secret_access_key or None,
            session_token=settings.s3_session_token or None,region_name=settings.s3_region))
    else:
        objects = FileSystemObjectStore(settings.objects_dir or settings.data_dir/'objects')
    videos = [video_id] if video_id else [v['id'] for v in repository.list_videos() if v['status']=='ready']
    results = []
    with ModelClient(settings) as models:
        for identity in videos:
            try:
                result = rebuild_video_index(identity,settings,repository,objects,models)
            except Exception as exc:
                result = dict(video_id=identity,status='failed',error_code='local_reindex_failed',error_type=type(exc).__name__)
            results.append(result)
            print(json.dumps(result),flush=True)
    return 1 if any(r['status']=='failed' for r in results) else 0
