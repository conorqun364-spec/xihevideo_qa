"""Run migrated tools on one registered video and save sanitized validation results."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from xihevideo_causal_qa.app.providers import ModelClient
from xihevideo_causal_qa.app.repository import AppRepository
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.model_tools.service import ModelToolError, ModelToolService
from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', action='append', default=[])
    parser.add_argument('--video-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tool', action='append', default=[])
    args = parser.parse_args()
    settings = Settings.from_env(config_files=args.config)
    repository = AppRepository(settings.database_path or settings.data_dir/'application.sqlite3',
        database_url=settings.database_url)
    objects = FileSystemObjectStore(settings.objects_dir or settings.data_dir/'objects')
    video = repository.get_video(args.video_id)
    if video is None or video['status'] != 'ready':
        raise SystemExit('A ready, registered video is required.')
    results = []
    identities = {}
    with ModelClient(settings) as models:
        service = ModelToolService(settings, repository, objects, models)
        try:
            tools = args.tool or [row['name'] for row in service.catalog()]
            if not args.tool:
                tools.insert(tools.index('detect_keywords'), 'transcribe_audio_local')
            for name in tools:
                tool = 'transcribe_audio' if name=='transcribe_audio_local' else name
                end = min(6000, video['duration_ms'])
                request = dict(start_ms=0, end_ms=end, max_frames=1)
                if tool in {'detect_objects','extract_vehicle_features','recognize_plate',
                        'classify_sensitive_content','detect_faces','detect_traffic_accident','recognize_ocr'}:
                    request['timestamp_ms'] = min(4000, end-1)
                if tool=='recognize_video_actions':
                    request.update(labels=['walk'], scan_stride_ms=2000)
                if tool=='vlm_analyze_clip':
                    request.update(question='Describe what is actually visible in the provided video frames.', max_frames=3)
                if name=='transcribe_audio_local':
                    request['backend']='local'
                if tool=='detect_keywords':
                    request['keywords']=['test']
                if tool=='track_objects' and 'detect_objects' in identities:
                    request['detection_artifact_id']=identities['detect_objects']
                if tool=='audio_visual_fusion':
                    request['result_artifact_ids']=[identities[key] for key in ('vlm_analyze_clip','transcribe_audio')
                        if key in identities]
                started = time.monotonic()
                try:
                    result = service.invoke(video['id'], tool, request)
                    assert service.read_result(video['id'], result['artifact_id'])==result
                    identities[name]=result['artifact_id']
                    row = dict(name=name, status=result['status'], elapsed_ms=result['elapsed_ms'],
                        artifact_id=result['artifact_id'], inference_models=result['inference_models'],
                        replay_verified=True, data=result['data'])
                except ModelToolError as exc:
                    row = dict(name=name, status='failed', error_code=exc.code, http_status=exc.status,
                        elapsed_ms=round((time.monotonic()-started)*1000,2))
                results.append(row)
                print(json.dumps({key:value for key,value in row.items() if key!='data'}), flush=True)
        finally:
            service.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(video_id=video['id'],results=results),ensure_ascii=True,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
