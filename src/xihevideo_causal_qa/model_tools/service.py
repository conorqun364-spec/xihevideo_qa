"""Run migrated model tools against trusted, revision-bound application media."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import tempfile
import time
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import BoundedSemaphore, Condition, RLock, Timer
from uuid import uuid4

from xihevideo_causal_qa.app.media import MediaProcessor
from xihevideo_causal_qa.app.query_providers import QueryCancellation, StoredEvidence
from xihevideo_causal_qa.contracts import canonical_json
from xihevideo_causal_qa.services.revision_contracts import ScopeContext, validate_revision_scope
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore
from xihevideo_causal_qa.storage.media_repository import MediaRepository

from .catalog import MODEL_TOOLS, MODEL_TOOL_INDEX


class ModelToolError(RuntimeError):
    def __init__(self, code, status=422):
        self.code, self.status = code, status
        super().__init__(code)


_ARGS = {'start_ms', 'end_ms', 'timestamp_ms', 'frame_ids', 'max_frames', 'labels', 'classes',
    'keywords', 'question', 'query', 'score_threshold', 'scan_stride_ms', 'max_segments',
    'language', 'backend', 'detection_artifact_id', 'result_artifact_ids'}
_PRIVATE = {'image_path', 'video_path', 'audio_path', 'cache_path', 'storage_key', 'artifact_path',
    'model_path', 'model_dir', 'model_uri', 'endpoint', 'endpoint_url', 'endpoint_path', 'api_key',
    'authorization', 'dependency_failures', 'python_executable', 'sys_prefix', 'project_root',
    'expected_virtual_env', 'virtual_env', 'traceback', 'raw_response', 'error', 'failed_batches'}


class _Deadline:
    def __init__(self, seconds):
        self.expires = time.monotonic()+seconds
        self._lock = RLock()
        self._callbacks = set()
        self._cancelled = False
        self._timer = Timer(seconds, self._cancel)
        self._timer.daemon = True
        self._timer.start()

    @property
    def remaining_seconds(self):
        return max(.001, self.expires-time.monotonic())

    def _cancel(self):
        with self._lock:
            self._cancelled = True
            callbacks = tuple(self._callbacks)
            self._callbacks.clear()
        for callback in callbacks:
            try:
                callback()
            except Exception:
                pass

    def add_cancel_callback(self, callback):
        with self._lock:
            self.raise_if_cancelled()
            self._callbacks.add(callback)

    def remove_cancel_callback(self, callback):
        with self._lock:
            self._callbacks.discard(callback)

    def raise_if_cancelled(self):
        if self._cancelled or time.monotonic()>=self.expires:
            raise ModelToolError('model_tool_timeout',504)

    def close(self):
        self._timer.cancel()
        with self._lock:
            self._callbacks.clear()


def _public(value):
    if isinstance(value, dict):
        return {key: _public(item) for key, item in value.items() if key not in _PRIVATE
                and not key.endswith(('_path', '_dir'))}
    if isinstance(value, (tuple, list)):
        return [_public(item) for item in value]
    return value


class ModelToolService:
    def __init__(self, settings, repository, objects, models, *, providers=None):
        self.settings, self.repository, self.objects, self.models = settings, repository, objects, models
        self.providers = dict(providers or {})
        self.media = MediaProcessor(settings)
        self._lock = RLock()
        self._condition = Condition(self._lock)
        self._slots = BoundedSemaphore(settings.max_workers)
        self._closed = False
        self._active = 0
        self._inference_status = {}

    def catalog(self):
        store = self.settings.model_store_dir
        tools = []
        for spec in MODEL_TOOLS:
            status = 'configured' if self.settings.model_base_url else 'not_configured'
            backend = 'remote_model_or_chat'
            model = self.settings.vision_chat_model or self.settings.vlm_model
            if spec.provider == 'action':
                dependencies = all(importlib.util.find_spec(name) for name in ('torch','torchvision','pytorchvideo','cv2','numpy'))
                present = all((store / spec.model_id / name).is_file() for name in (
                    'slow_r50_ava_v2_2.pyth', 'ssdlite320_person.pth', 'ava_action_list.pbtxt'))
                status = 'configured' if dependencies and present else 'dependency_missing' if not dependencies else 'model_missing'
                backend, model = 'local_pytorch', spec.model_id
            elif spec.provider == 'rules' or spec.provider == 'signal':
                status, backend, model = 'available', 'local_signal' if spec.provider == 'signal' else 'local_rules', spec.model_id
            elif spec.provider == 'asr':
                status = 'configured' if self.settings.asr_base_url or self.settings.model_base_url else 'not_configured'
                backend, model = self.settings.asr_protocol, self.settings.asr_model
            elif spec.provider == 'ocr':
                status = 'configured' if self.settings.ocr_base_url or self.settings.model_base_url else 'not_configured'
                backend, model = 'remote_ocr', self.settings.ocr_model
            elif spec.provider == 'vlm':
                model = self.settings.vlm_model
            tools.append({**asdict(spec), 'model_id': self._model_id(spec), 'status':status,
                'backend':backend, 'inference_model':model,
                'inference_status':self._inference_status.get(spec.name,'unchecked'),
                'max_window_ms':12000, 'max_frames':12})
        return tools

    def _model_id(self, spec):
        return (self.settings.vlm_model if spec.provider == 'vlm' else
                self.settings.asr_model if spec.provider == 'asr' else
                self.settings.ocr_model if spec.provider == 'ocr' else spec.model_id)

    def _provider(self, name):
        with self._lock:
            if self._closed:
                raise ModelToolError('model_tool_unavailable',503)
            if name in self.providers:
                return self.providers[name]
            from .providers.model_providers import RemoteModelProvider, LocalVoskAsrProvider, LocalAudioSignalProvider
            root = self.objects.root
            if name in {'vision','ocr','vlm'}:
                base = self.settings.ocr_base_url if name == 'ocr' else ''
                key = self.settings.ocr_api_key if name == 'ocr' else ''
                base = base or self.settings.model_base_url
                if not base:
                    raise ModelToolError('model_tool_unavailable',503)
                inherited_key = self.settings.model_api_key if base==self.settings.model_base_url else ''
                provider = RemoteModelProvider(api_key=key or inherited_key, base_url=base,
                    timeout_seconds=self.settings.timeout, storage_root=root, tls_verify=self.settings.tls_verify,
                    default_vlm_model=self.settings.vlm_model, default_ocr_model=self.settings.ocr_model,
                    default_small_vision_chat_model=self.settings.vision_chat_model or self.settings.vlm_model,
                    ocr_endpoint_path=self.settings.ocr_endpoint_path,
                    small_vision_model_endpoint_paths=json.loads(self.settings.model_tool_endpoints))
            elif name == 'local_asr':
                provider = LocalVoskAsrProvider(storage_root=root, model_store_root=self.settings.model_store_dir,
                    ffmpeg_bin=self.settings.ffmpeg)
            elif name == 'signal':
                provider = LocalAudioSignalProvider(storage_root=root)
            elif name == 'action':
                try:
                    from .providers.ava_action_recognition_provider import AvaActionRecognitionProvider
                    from .providers.slow_r50_ava_runtime import SlowR50AvaRuntime
                    provider = AvaActionRecognitionProvider(runtime=SlowR50AvaRuntime(
                        model_dir=self.settings.model_store_dir / 'slow-r50-ava-v2.2',
                        cache_dir=self.settings.data_dir / 'model-tools-cache', device=self.settings.action_device))
                except (ImportError, ModuleNotFoundError):
                    raise ModelToolError('model_tool_dependency_missing',503) from None
            else:
                raise ModelToolError('model_tool_unavailable',503)
            self.providers[name] = provider
            return provider

    def _request(self, video, args):
        if not isinstance(args, dict) or set(args) - _ARGS:
            raise ModelToolError('model_tool_arguments_invalid')
        request = dict(args)
        for field in ('start_ms','end_ms','timestamp_ms','max_frames','scan_stride_ms','max_segments'):
            if field in request and (type(request[field]) is not int or request[field] < 0):
                raise ModelToolError('model_tool_arguments_invalid')
        for field in ('frame_ids','labels','classes','keywords','result_artifact_ids'):
            if field in request and (not isinstance(request[field],list) or len(request[field])>32 or
                    any(not isinstance(value,str) or not 1<=len(value)<=200 for value in request[field])):
                raise ModelToolError('model_tool_arguments_invalid')
        for field in ('question','query','language','detection_artifact_id'):
            if field in request and (not isinstance(request[field],str) or len(request[field])>8000):
                raise ModelToolError('model_tool_arguments_invalid')
        if request.get('backend','auto') not in {'auto','remote','local'}:
            raise ModelToolError('model_tool_arguments_invalid')
        score = request.get('score_threshold',.5)
        if type(score) not in (int,float) or not math.isfinite(score) or not 0<=score<=1:
            raise ModelToolError('model_tool_arguments_invalid')
        start = request.get('start_ms',0)
        end = request.get('end_ms',min(video['duration_ms'],start+12000))
        if not 0<=start<end<=video['duration_ms'] or end-start>12000:
            raise ModelToolError('model_tool_interval_invalid')
        if 'timestamp_ms' in request and not start<=request['timestamp_ms']<end:
            raise ModelToolError('model_tool_interval_invalid')
        if not 1<=request.get('max_frames',6)<=12 or not 1<=request.get('max_segments',20)<=100:
            raise ModelToolError('model_tool_arguments_invalid')
        if not 100<=request.get('scan_stride_ms',1000)<=12000:
            raise ModelToolError('model_tool_arguments_invalid')
        return {**request,'start_ms':start,'end_ms':end,'max_frames':request.get('max_frames',6)}

    def _stores(self, connection):
        media = MediaRepository(connection, storage_checksum_reader=lambda key:
            'sha256:'+hashlib.sha256(self.objects.read(key)).hexdigest())
        return media,FileSystemArtifactStore(self.objects,media)

    def invoke(self, video_id, tool_name, args):
        with self._condition:
            if self._closed:
                raise ModelToolError('model_tool_unavailable',503)
        spec = MODEL_TOOL_INDEX.get(tool_name)
        if spec is None:
            raise ModelToolError('model_tool_not_found',404)
        video = self.repository.get_video(video_id)
        if video is None:
            raise ModelToolError('video_not_found',404)
        if video['status']!='ready' or not (video.get('metadata') or {}).get('scope'):
            raise ModelToolError('index_not_ready',409)
        request = self._request(video,args)
        if request.get('backend')=='local' and spec.provider not in {'asr','action','signal','rules'}:
            raise ModelToolError('model_tool_arguments_invalid')
        if request.get('backend')=='remote' and spec.provider in {'action','signal','rules'}:
            raise ModelToolError('model_tool_arguments_invalid')
        with self._condition:
            if self._closed:
                raise ModelToolError('model_tool_unavailable',503)
            self._active += 1
        if not self._slots.acquire(timeout=min(1,self.settings.timeout)):
            with self._condition:
                self._active -= 1
                self._condition.notify_all()
            raise ModelToolError('model_tool_busy',429)
        started = time.monotonic()
        try:
            with closing(_Deadline(self.settings.timeout)) as token:
                result = self._invoke(video,spec,request,started,token)
            self._inference_status[spec.name] = result['status']
            return result
        except ModelToolError as exc:
            self._inference_status[spec.name] = exc.code
            raise
        except Exception:
            self._inference_status[spec.name] = 'failed'
            raise ModelToolError('model_tool_provider_failed',502) from None
        finally:
            self._slots.release()
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def _invoke(self, video, spec, request, started, token):
        if spec.name != 'track_objects' and request.get('detection_artifact_id'):
            raise ModelToolError('model_tool_arguments_invalid')
        if spec.name != 'audio_visual_fusion' and request.get('result_artifact_ids'):
            raise ModelToolError('model_tool_arguments_invalid')
        language = request.get('language')
        if spec.name == 'transcribe_audio' and language:
            if request.get('backend') == 'local':
                if language.lower() not in {'zh', 'zh-cn', '中文', 'chinese'}:
                    raise ModelToolError('model_tool_arguments_invalid')
            elif language != self.settings.asr_language:
                raise ModelToolError('model_tool_arguments_invalid')
        scope = ScopeContext(**video['metadata']['scope'])
        if scope.video_id!=video['id'] or scope.revision_id!=video['revision_id'] or scope.source_checksum!=video['checksum']:
            raise ModelToolError('model_tool_source_mismatch',409)
        with closing(self.repository.connection()) as connection:
            media, artifacts = self._stores(connection)
            revision = media.get_revision(scope)
            if media.get_revision_metadata(scope.revision_id).status.value!='active':
                raise ModelToolError('model_tool_source_mismatch',409)
            evidence = StoredEvidence(connection,artifacts,self.repository.list_evidence(video['id']),scope,
                                      video['duration_ms'],QueryCancellation(None))
            rows = sorted((row for row in evidence.rows.values() if row['id'] in evidence.images and
                request['start_ms']<=row['start_ms']<request['end_ms']),key=lambda row:(row['start_ms'],row['id']))
            requested_ids = request.get('frame_ids')
            if requested_ids is not None:
                if not requested_ids or not set(requested_ids)<= {row['id'] for row in rows}:
                    raise ModelToolError('model_tool_frame_not_found',404)
                rows = [row for row in rows if row['id'] in requested_ids]
            if 'timestamp_ms' in request and rows:
                rows = [min(rows,key=lambda row:abs(row['start_ms']-request['timestamp_ms']))]
            maximum = request['max_frames']
            if len(rows)>maximum:
                indexes = [round(i*(len(rows)-1)/(maximum-1)) for i in range(maximum)] if maximum>1 else [0]
                rows = [rows[i] for i in indexes]
            if spec.input_kind=='frames' and not rows:
                raise ModelToolError('model_tool_frames_missing',409)
            frames = []
            source_refs = [scope.revision_id]
            dependencies = []
            dependency_ids = list(request.get('result_artifact_ids', []))
            if request.get('detection_artifact_id'):
                dependency_ids.append(request['detection_artifact_id'])
            for dependency_id in dict.fromkeys(dependency_ids):
                try:
                    dependency = artifacts.get_reference(dependency_id)
                    validate_revision_scope(scope, dependency.scope)
                    if dependency.kind is not ArtifactKind.RUNTIME_OBSERVATION:
                        raise ValueError
                    dependencies.append(dependency)
                    source_refs.append(dependency.artifact_id)
                except Exception:
                    raise ModelToolError('model_tool_result_not_found',404) from None
            for row in rows:
                ref = evidence.references[row['thumbnail_artifact_id']]
                path = self.objects.path_for(ref.storage_key)
                frames.append(dict(frame_id=row['id'],timestamp_ms=row['start_ms'],image_path=str(path),
                    storage_key=ref.storage_key,artifact_id=ref.artifact_id))
                source_refs.append(ref.artifact_id)
            source = self.objects.path_for(video['storage_key'])
            if revision.storage_key!=video['storage_key'] or revision.duration_ms!=video['duration_ms']:
                raise ModelToolError('model_tool_source_mismatch',409)
            with Path(source).open('rb') as handle:
                actual = hashlib.file_digest(handle,'sha256').hexdigest()
            if scope.source_checksum!='sha256:'+actual:
                raise ModelToolError('model_tool_source_mismatch',409)
            args = {**request,'video_id':video['id'],'model_id':self._model_id(spec),
                    'model_version':'migrated-v1','frames':frames,'video_path':str(source),
                    'media_fingerprint':revision.revision.media_fingerprint,'_cancellation_token':token}
            token.raise_if_cancelled()
            raw = self._execute(spec,args,frames,evidence)
            token.raise_if_cancelled()
            self._validate_result(raw,request,frames,source_video=spec.input_kind=='video')
            if spec.name == 'detect_keywords':
                source_refs.extend(row['artifact_id'] for row in evidence.rows.values()
                    if row['modality'] == 'asr' and request['start_ms'] <= row['start_ms'] < row['end_ms'] <= request['end_ms'])
            result = dict(tool_name=spec.name,model_id=self._model_id(spec),video_id=video['id'],
                status='unsupported' if raw.get('status')=='unsupported_action' else
                    'partial' if 'partial' in str(raw.get('provider_status','')) else 'succeeded',
                observation_only=True,semantics=spec.semantics,
                inference_models=self._inference_models(raw, spec, request),
                start_ms=request['start_ms'],end_ms=request['end_ms'],
                source_frames=[{key:row[key] for key in ('frame_id','timestamp_ms','artifact_id')} for row in frames],
                elapsed_ms=round((time.monotonic()-started)*1000,2),data=_public(raw))
            result_id = uuid4().hex
            blob = canonical_json(result).encode()
            reference = ArtifactRef.create(kind=ArtifactKind.RUNTIME_OBSERVATION,scope=scope,
                storage_key=f'model-tools/{video["id"]}/{result_id}.json',content_digest='sha256:'+hashlib.sha256(blob).hexdigest(),
                size_bytes=len(blob),media_type='application/json',source_refs=tuple(dict.fromkeys(source_refs)),
                provenance=('model-tools:migrated-xihevideo:v1',f'tool:{spec.name}'),created_at=datetime.now(timezone.utc))
            artifacts.put(blob,reference)
            for ref_id in (reference.artifact_id,*source_refs[1:]):
                media.add_active_artifact_reference(ref_id,reference_type='model_tool_result',owner_id=result_id,
                                                     created_at=datetime.now(timezone.utc))
            return {**result,'artifact_id':reference.artifact_id}

    def _inference_models(self, raw, spec, request):
        models = set()
        def collect(value):
            if isinstance(value,dict):
                if isinstance(value.get('model'),str) and value['model']:
                    models.add(value['model'])
                for item in value.values(): collect(item)
            elif isinstance(value,(list,tuple)):
                for item in value: collect(item)
        collect(raw.get('raw_response',{}))
        for frame in raw.get('frames',[]):
            collect(frame.get('raw_response',{}))
        if spec.provider=='action':
            models.add(spec.model_id)
        elif spec.provider=='asr':
            models.add('vosk-model-small-cn-0.22' if request.get('backend')=='local' else self.settings.asr_model)
        return sorted(models)

    @staticmethod
    def _observation_intervals(result, *, audio):
        """Extract intervals supported by emitted observations, not request windows."""
        tool = result.get('tool_name')
        data = result.get('data') or {}
        values = []
        if audio and tool == 'transcribe_audio':
            values = data.get('segments') or []
        elif audio and tool == 'detect_sound_events':
            values = data.get('events') or data.get('sound_events') or []
        elif not audio and tool == 'vlm_analyze_clip':
            if data.get('event_detected'):
                values = [data]
        elif not audio and tool == 'detect_objects':
            values = data.get('objects') or []
        elif not audio and tool == 'track_objects':
            values = data.get('tracks') or []
        elif not audio:
            values = data.get('frames') or []
        intervals = []
        for value in values:
            if not isinstance(value, dict):
                continue
            start = value.get('start_ms', value.get('timestamp_ms'))
            end = value.get('end_ms', value.get('timestamp_ms'))
            if type(start) is int and type(end) is int and start <= end:
                intervals.append((start, max(start + 1, end)))
        return intervals

    def _execute(self, spec, args, frames, evidence):
        if spec.name=='recognize_video_actions':
            return self._provider('action').recognize_video_actions(args)
        if spec.name=='detect_keywords':
            transcripts = [row for row in evidence.rows.values() if row['modality']=='asr' and
                args['start_ms']<=row['start_ms']<row['end_ms']<=args['end_ms']]
            if not transcripts:
                raise ModelToolError('model_tool_transcript_missing',409)
            return dict(keywords=[dict(keyword=keyword,evidence_id=row['id'],start_ms=row['start_ms'],end_ms=row['end_ms'])
                for row in transcripts for keyword in args.get('keywords',[]) if keyword in row['description']],
                provider_status='local_rules')
        if spec.name=='audio_visual_fusion':
            ids = args.get('result_artifact_ids',[])
            if not 2<=len(ids)<=4:
                raise ModelToolError('model_tool_arguments_invalid')
            values = [self.read_result(args['video_id'],identity) for identity in ids]
            kinds = [MODEL_TOOL_INDEX[row['tool_name']].input_kind for row in values]
            if len(set(ids))!=len(ids) or not any(kind in {'audio','transcript'} for kind in kinds) or not any(
                    kind in {'frames','video'} for kind in kinds):
                raise ModelToolError('model_tool_arguments_invalid')
            start = max(args['start_ms'], *(row['start_ms'] for row in values))
            end = min(args['end_ms'], *(row['end_ms'] for row in values))
            audio_intervals = [interval for row in values
                if MODEL_TOOL_INDEX[row['tool_name']].input_kind in {'audio','transcript'}
                for interval in self._observation_intervals(row, audio=True)]
            visual_intervals = [interval for row in values
                if MODEL_TOOL_INDEX[row['tool_name']].input_kind in {'frames','video'}
                for interval in self._observation_intervals(row, audio=False)]
            overlap_pairs = set()
            for audio_start, audio_end in audio_intervals:
                for visual_start, visual_end in visual_intervals:
                    overlap_start = max(args['start_ms'], start, audio_start, visual_start)
                    overlap_end = min(args['end_ms'], end, audio_end, visual_end)
                    if overlap_start < overlap_end:
                        overlap_pairs.add((overlap_start, overlap_end))
            overlaps = [dict(start_ms=item[0], end_ms=item[1]) for item in sorted(overlap_pairs)]
            return dict(provider_status='local_rules',source_artifact_ids=ids,
                overlaps=overlaps,causal_inference=False,observation_overlap_only=True)
        if spec.input_kind=='audio':
            with tempfile.TemporaryDirectory(prefix='model-audio-',dir=self.objects.root) as folder:
                audio = Path(folder)/'audio.wav'
                command = self.media._ffmpeg(Path(args['video_path']))+['-ss',str(args['start_ms']/1000),
                    '-t',str((args['end_ms']-args['start_ms'])/1000),'-map','0:a:0','-vn','-ac','1','-ar','16000',
                    '-c:a','pcm_s16le','-f','wav',str(audio)]
                self.media._run(command,deadline=time.monotonic()+self.settings.timeout,output_directory=Path(folder))
                audio_args={**args,'audio_path':str(audio)}
                if spec.name=='detect_sound_events':
                    return self._provider('signal').detect_sound_events(audio_args)
                if args.get('backend')=='local':
                    return self._provider('local_asr').transcribe_audio(audio_args)
                value=self.models.transcribe(audio)
                segments=value.get('segments') or []
                return dict(provider_status='configured_asr',text=value.get('text',''),segments=[dict(
                    start_ms=args['start_ms']+round(row['start']*1000),
                    end_ms=args['start_ms']+round(row['end']*1000),text=row['text']) for row in segments])
        provider=self._provider(spec.provider)
        frame_set=dict(video_id=args['video_id'],frames=frames,frame_set_id='model-tool-source')
        if spec.name=='detect_objects':
            return provider.detect_objects(frame_set,args)
        if spec.name=='track_objects':
            if args.get('detection_artifact_id'):
                saved=self.read_result(args['video_id'],args['detection_artifact_id'])
                if saved['tool_name']!='detect_objects' or not args['start_ms']<=saved['start_ms']<saved['end_ms']<=args['end_ms']:
                    raise ModelToolError('model_tool_arguments_invalid')
                detection=saved['data']
                if saved.get('status') == 'partial' or 'partial' in str(detection.get('provider_status','')):
                    detection = {**detection, 'provider_status': 'remote_model_partial'}
            else:
                detection=provider.detect_objects(frame_set,args)
                self._validate_result(detection,args,frames)
            tracked = provider.track_objects(detection,args)
            if 'partial' in str(detection.get('provider_status','')):
                tracked = {**tracked, 'provider_status': 'remote_model_partial',
                           'warnings': [*tracked.get('warnings', []), 'tracking used partial detections']}
            return tracked
        if spec.name=='vlm_analyze_clip':
            clip={key:args[key] for key in ('video_id','start_ms','end_ms')}
            return provider.analyze_clip(clip,{**args,'media':{'keyframes':frames}})
        results=[]
        for frame in frames:
            raw=getattr(provider,spec.name)({**args,**frame,'start_ms':frame['timestamp_ms'],
                                           'end_ms':min(args['end_ms'],frame['timestamp_ms']+1)})
            self._validate_result(raw,args,frames)
            results.append({**raw,'frame_id':frame['frame_id'],'timestamp_ms':frame['timestamp_ms']})
        return dict(frames=results,provider_status='remote_model')

    @staticmethod
    def _validate_result(value, request, frames, *, source_video=False):
        if not isinstance(value,dict):
            raise ModelToolError('model_tool_result_invalid',502)
        if value.get('status') in {'unavailable','failed','error','audio_not_found'} or any(
                part in str(value.get('provider_status','')) for part in ('unavailable','missing','not_configured')):
            raise ModelToolError('model_tool_unavailable',503)
        identities={row['frame_id']:row['timestamp_ms'] for row in frames}
        def visit(row):
            if isinstance(row,dict):
                for field in ('timestamp_ms','start_ms','end_ms'):
                    if field in row and (type(row[field]) is not int or not request['start_ms']<=row[field]<=request['end_ms']):
                        raise ModelToolError('model_tool_result_invalid',502)
                if 'start_ms' in row and 'end_ms' in row and row['end_ms'] < row['start_ms']:
                    raise ModelToolError('model_tool_result_invalid',502)
                if row.get('frame_id') and row['frame_id'] not in identities and not source_video:
                    raise ModelToolError('model_tool_result_invalid',502)
                if row.get('frame_id') in identities and 'timestamp_ms' in row and identities[row['frame_id']]!=row['timestamp_ms']:
                    raise ModelToolError('model_tool_result_invalid',502)
                for item in row.values(): visit(item)
            elif isinstance(row,(list,tuple)):
                for item in row: visit(item)
            elif isinstance(row,float) and not math.isfinite(row):
                raise ModelToolError('model_tool_result_invalid',502)
        visit(_public(value))
        if len(canonical_json(value))>2*1024*1024:
            raise ModelToolError('model_tool_result_invalid',502)

    def read_result(self, video_id, artifact_id):
        video=self.repository.get_video(video_id)
        if video is None or not (video.get('metadata') or {}).get('scope'):
            raise ModelToolError('video_not_found',404)
        with closing(self.repository.connection()) as connection:
            _,artifacts=self._stores(connection)
            try:
                reference=artifacts.get_reference(artifact_id)
                validate_revision_scope(ScopeContext(**video['metadata']['scope']),reference.scope)
                if reference.kind is not ArtifactKind.RUNTIME_OBSERVATION or 'model-tools:migrated-xihevideo:v1' not in reference.provenance:
                    raise ValueError
                result=json.loads(artifacts.read(reference))
            except Exception:
                raise ModelToolError('model_tool_result_not_found',404) from None
        return {**result,'artifact_id':reference.artifact_id}

    def close(self):
        with self._condition:
            self._closed=True
            deadline = time.monotonic() + max(0.1, self.settings.timeout)
            while self._active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            for provider in {id(value):value for value in self.providers.values()}.values():
                close=getattr(provider,'close',None)
                if callable(close): close()
            return True
