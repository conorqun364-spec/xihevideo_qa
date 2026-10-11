import pytest


@pytest.mark.parametrize('reopen', [False, True])
@pytest.mark.parametrize('operation', ['read', 'path_for'])
def test_corrupt_cache_hit_is_repaired_from_remote(tmp_path, monkeypatch, reopen, operation):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    key = 'videos/video.mp4'
    store.put(key, b'original video')
    path = store.cache.path_for(key)
    path.write_bytes(b'corrupt! video')
    if reopen:
        store = CachedObjectStore(tmp_path / 'cache', remote)
    reads = []
    original_read = remote.read
    def tracked_read(key):
        reads.append(key)
        return original_read(key)
    monkeypatch.setattr(remote, 'read', tracked_read)
    value = store.read(key) if operation == 'read' else store.path_for(key).read_bytes()
    assert value == b'original video'
    assert reads == [key]
    assert path.read_bytes() == b'original video'
    assert store.read(key) == b'original video'
    assert reads == [key]


def test_legacy_cache_without_digest_is_revalidated_from_remote(tmp_path):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    remote.put('legacy.mp4', b'original')
    legacy = FileSystemObjectStore(tmp_path / 'cache')
    legacy.put('legacy.mp4', b'tampered')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    assert store.path_for('legacy.mp4').read_bytes() == b'original'


def test_corrupt_cache_never_masks_remote_unavailability(tmp_path, monkeypatch):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    store.put('video.mp4', b'original')
    store.cache.path_for('video.mp4').write_bytes(b'tampered')
    def unavailable(key):
        raise ConnectionError('remote unavailable')
    monkeypatch.setattr(remote, 'read', unavailable)
    with pytest.raises(ConnectionError):
        store.path_for('video.mp4')
    with pytest.raises(ConnectionError):
        store.read('video.mp4')


def test_missing_remote_never_returns_corrupt_local_file(tmp_path):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    store.put('video.mp4', b'original')
    store.cache.path_for('video.mp4').write_bytes(b'tampered')
    remote.delete('video.mp4')
    assert not store.path_for('video.mp4').exists()
    with pytest.raises(FileNotFoundError):
        store.read('video.mp4')


def test_remote_repair_must_match_persisted_digest(tmp_path):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    store.put('video.mp4', b'original')
    store.cache.path_for('video.mp4').write_bytes(b'tampered')
    remote.path_for('video.mp4').write_bytes(b'wrong origin')
    with pytest.raises(ValueError, match='integrity'):
        store.path_for('video.mp4')


def test_cache_hit_validation_has_bounded_memory_and_works_offline_after_restart(tmp_path, monkeypatch):
    import tracemalloc
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    store.put('large.mp4', b'v' * (24 * 1024 * 1024))
    store = CachedObjectStore(tmp_path / 'cache', remote)
    def unavailable(key):
        raise AssertionError('valid cache hit must not download the video')
    monkeypatch.setattr(remote, 'read', unavailable)
    tracemalloc.start()
    try:
        path = store.path_for('large.mp4')
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert path.stat().st_size == 24 * 1024 * 1024
    assert peak < 4 * 1024 * 1024


def test_same_length_corruption_with_original_timestamp_is_detected(tmp_path):
    import os
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    store.put('video.mp4', b'original')
    path = store.cache.path_for('video.mp4')
    before = path.stat()
    path.write_bytes(b'tampered')
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert store.path_for('video.mp4').read_bytes() == b'original'


def test_damaged_integrity_metadata_is_rebuilt_from_remote(tmp_path):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    store.put('video.mp4', b'original')
    for file in store.root.rglob('*'):
        if file.is_file() and file != store.cache.path_for('video.mp4'):
            file.write_bytes(b'invalid metadata')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    assert store.read('video.mp4') == b'original'
    store.cache.path_for('video.mp4').write_bytes(b'tampered')
    assert store.read('video.mp4') == b'original'


def test_idempotent_put_repairs_cache_and_delete_allows_new_content(tmp_path):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    store.put('video.mp4', b'original')
    store.cache.path_for('video.mp4').write_bytes(b'tampered')
    store.put('video.mp4', b'original')
    assert store.read('video.mp4') == b'original'
    store.delete('video.mp4')
    store.put('video.mp4', b'new content')
    assert store.read('video.mp4') == b'new content'


def test_corruption_between_path_validation_and_read_is_not_returned(tmp_path, monkeypatch):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    store.put('video.mp4', b'original')
    original_read = store.cache.read
    def corrupt_then_read(key):
        store.cache.path_for(key).write_bytes(b'tampered')
        return original_read(key)
    monkeypatch.setattr(store.cache, 'read', corrupt_then_read)
    with pytest.raises(ValueError, match='integrity'):
        store.read('video.mp4')


def test_integrity_directory_cannot_be_used_as_an_object_key(tmp_path):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    for operation in (lambda: store.put('.cache-integrity/x', b'object'),
                      lambda: store.path_for('.cache-integrity/x'),
                      lambda: store.read('.cache-integrity/x'),
                      lambda: store.delete('.cache-integrity/x')):
        with pytest.raises(ValueError, match='reserved'):
            operation()
    assert not remote.path_for('.cache-integrity/x').exists()


def test_remote_backed_store_survives_local_cache_loss(tmp_path):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    store.put('videos/video.mp4', b'content')
    assert remote.read('videos/video.mp4') == b'content'
    store.path_for('videos/video.mp4').unlink()
    assert store.path_for('videos/video.mp4').read_bytes() == b'content'
    store.delete('videos/video.mp4')
    with pytest.raises(FileNotFoundError):
        remote.read('videos/video.mp4')


def test_import_publishes_remote_before_the_file_is_usable(tmp_path):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    remote = FileSystemObjectStore(tmp_path / 'remote')
    store = CachedObjectStore(tmp_path / 'cache', remote)
    source = tmp_path / 'source'
    source.write_bytes(b'video bytes')
    store.publish_file(source, 'videos/video.mp4')
    assert remote.read('videos/video.mp4') == b'video bytes'
    assert store.read('videos/video.mp4') == b'video bytes'
    source.write_bytes(b'other')
    with pytest.raises(FileExistsError):
        store.publish_file(source, 'videos/video.mp4')


def test_remote_failure_does_not_publish_local_success(tmp_path):
    from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
    class Unavailable:
        def put(self, key, value):
            raise ConnectionError('unavailable')
    store = CachedObjectStore(tmp_path / 'cache', Unavailable())
    with pytest.raises(ConnectionError):
        store.put('videos/video.mp4', b'video')
    assert not (tmp_path / 'cache' / 'videos' / 'video.mp4').exists()
