import tracemalloc

from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore


def test_small_object_read_does_not_allocate_the_gigabyte_limit(tmp_path):
    store = FileSystemObjectStore(tmp_path)
    store.put('small', b'a' * 1024)
    tracemalloc.start()
    try:
        assert store.read('small') == b'a' * 1024
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * 1024 * 1024
