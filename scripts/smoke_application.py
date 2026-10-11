"""Exercise a running application's real upload, analysis and QA APIs."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    parser.add_argument('--question', action='append', default=[])
    parser.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=120, trust_env=False) as client:
        def request(method, path, **kwargs):
            response = client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()

        if os.environ.get('XIHE_API_TOKEN'):
            request('POST', '/api/session', json={'token': os.environ['XIHE_API_TOKEN']})
        with args.video.open('rb') as source:
            video = request('POST', '/api/videos', files={'files': (args.video.name, source, 'video/mp4')})['items'][0]
        print(json.dumps({'uploaded': video['id'], 'name': video['name']}, ensure_ascii=True), flush=True)
        job = request('POST', f"/api/videos/{video['id']}/analyze")
        until, previous = time.monotonic() + args.timeout, None
        while time.monotonic() < until:
            jobs = request('GET', '/api/jobs')['items']
            current = next(item for item in jobs if item['id'] == job['id'])
            progress = (current['status'], current['stage'], current['progress'])
            if progress != previous:
                print(json.dumps({'job': job['id'], 'status': progress[0], 'stage': progress[1], 'progress': progress[2]}), flush=True)
                previous = progress
            if current['status'] not in ('pending', 'running'):
                if current['status'] != 'completed':
                    raise RuntimeError('analysis failed: ' + str(current.get('error')))
                break
            time.sleep(1)
        else:
            raise TimeoutError('analysis did not finish in the smoke deadline')
        evidence = request('GET', f"/api/videos/{video['id']}/evidence")['items']
        assert evidence, 'analysis produced no evidence'
        media = client.get(f"/api/videos/{video['id']}/media", headers={'Range': 'bytes=0-127'})
        assert media.status_code == 206 and len(media.content) == 128, 'media byte range failed'
        print(json.dumps({'evidence_count': len(evidence), 'media_range': 'passed'}), flush=True)
        for question in args.question:
            query = request('POST', f"/api/videos/{video['id']}/queries", json={'question': question})
            until = time.monotonic() + args.timeout
            while time.monotonic() < until:
                answer = request('GET', '/api/queries/' + query['id'])
                if answer['status'] not in ('pending', 'running'):
                    assert answer['status'] not in ('failed', 'cancelled', 'interrupted'), answer.get('error')
                    trace = request('GET', '/api/queries/' + query['id'] + '/trace')
                    assert trace.get('complete'), 'query trace is incomplete'
                    assert trace.get('status') in ('succeeded', 'unresolved'), (
                        'query execution failed: ' + str(trace.get('status')))
                    print(json.dumps({'query_id': query['id'], 'status': answer['status'], 'answer': answer.get('answer'),
                                      'citations': answer.get('citations'), 'gaps': answer.get('gaps'),
                                      'trace_complete': True, 'execution_status': trace['status']}, ensure_ascii=True), flush=True)
                    break
                time.sleep(1)
            else:
                raise TimeoutError('query did not finish in the smoke deadline')
        print(json.dumps({'result': 'passed', 'video_id': video['id']}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
