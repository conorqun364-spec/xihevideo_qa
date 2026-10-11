# Browser Workspace Checks

Production assets are in `src/xihevideo_causal_qa/app/static/`. Serve `index.html`
at `/` and the directory at `/static/`. No build step, npm installation, runtime
CDN, token storage, or backend dependency change is required. All API requests
are same-origin and use cookie credentials. Chinese text is UTF-8.

## API Expectations

- `GET /api/status`: `{status, version, providers, active_jobs, storage, authentication_required}`.
  Providers accept an array of `{service, status, detail?, error_code?}` or a map.
  `available` is healthy. Manual refresh invokes `POST /api/status/check` first;
  404/405 gracefully falls back to cached status. Background polling uses GET only.
- `POST /api/session`: `{token}`; cookie is managed by the browser. Protected 401
  opens login. Local servers without authentication work directly. No credentials
  are written to localStorage/sessionStorage. `DELETE /api/session` logs out.
- `GET /api/videos`, `GET /api/jobs`, `GET /api/videos/{id}/evidence`,
  `GET /api/videos/{id}/queries`: `{items: [...]}`.
- `POST /api/videos`: multipart with repeated `files`; returns `{items: [...]}`.
  Upload does not start analysis. Cancellation aborts the HTTP request and advises
  checking the library because an already-received file may have persisted.
- `GET /api/videos/{id}` returns a video record. `/media` supplies actual media
  with HTTP Range support. `thumbnail_url` points to a real accessible image,
  typically `/api/artifacts/{id}`. Missing images use an icon, never sample media.
- `POST /api/videos/{id}/analyze` and `POST /api/jobs/{id}/cancel`: no payload;
  return the job. Retry uses analyze. Job progress accepts a fraction or percent.
  Only pending `kind: "analysis"` jobs disable analysis; query jobs remain separate.
  Failed query retries are handled in question history, never through analyze.
- `POST /api/videos/{id}/queries`: `{question}` up to 8000 characters; returns a
  persisted query. Pending queries are polled through `GET /api/queries/{id}`.
  Answers accept a string or `{answer_text|text|answer, citations, gaps, status}`;
  outer citations/gaps also work. Citation timestamps and evidence IDs seek the
  current video; citations explicitly naming another video are disabled.
  Intervals shorter than one second show milliseconds. Known stage and gap codes
  have Chinese display labels; answer prose is preserved as returned by the server.
- Errors: `{detail: string, code: string}`. Network/timeout failures remain visible.
  Requests are bounded, polling backs off on failures, hidden pages pause timers,
  and pagehide aborts requests and clears timers. Mutations are never auto-retried.

## Run

```powershell
node --experimental-default-type=module --test tests/frontend/contracts.test.mjs

# Use an existing Playwright installation, or install it outside this repository.
$env:PLAYWRIGHT_MODULE = 'C:\path\to\playwright\index.mjs'
$env:FRONTEND_VIDEO_FILE = 'C:\path\to\actual-playable.mp4'
$env:FRONTEND_THUMBNAIL_FILE = 'C:\path\to\frame.jpg'
$env:FRONTEND_ARTIFACTS = 'C:\path\to\screenshots'
node tests/frontend/workspace.smoke.mjs
```

The smoke test launches installed Microsoft Edge, serves the actual production
static files, and intercepts only API calls with explicit test fixtures. An MP4
fixture may be generated using FFmpeg `testsrc2`; it is never shipped or displayed
by the application. The script checks auth/401 recovery, empty states, multipart
upload, filtering, cancel/retry, query polling, gaps/citations, seek with real
decoding, XSS text escaping, provider health, dropzone/file removal, draft isolation,
reload, unload, 320/390/768/1024/1440px overflow and JS errors. Screenshots include
empty/loaded desktop and mobile player/question views. These are frontend contract
checks, not evidence of live model/provider or full backend integration.

Read-only verification against an already running API with an ingested video:

```powershell
$env:FRONTEND_LIVE_URL = 'http://127.0.0.1:8765'
# Optional: otherwise the first ready video is selected.
$env:FRONTEND_VIDEO_ID = 'an-ingested-video-id'
node --experimental-default-type=module tests/frontend/live.smoke.mjs
```

This check reads actual video/evidence/history, verifies timestamp labels and
Chinese gaps, loads thumbnails, plays and pauses decoded media, seeks to a
nonzero evidence timestamp when available, and captures 1614x725
desktop and 390x844 mobile views. Desktop player height is capped at
`min(48vh, 560px)` with `object-fit: contain`; the evidence heading stays visible.
It does not upload, analyze, submit questions, or alter existing server records.

Optional frontend preview (returns an honest 503 until an API is connected):

```powershell
$env:FRONTEND_PORT = '4173'
# Optional, once the API is running:
$env:FRONTEND_API_ORIGIN = 'http://127.0.0.1:8765'
node tests/frontend/preview-server.mjs
```
