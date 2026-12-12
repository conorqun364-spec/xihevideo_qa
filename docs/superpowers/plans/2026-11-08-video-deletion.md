# Video deletion implementation plan

Goal: let the user remove a loaded video from the workspace with explicit UI confirmation.

Design: persist status=deleted as a workspace tombstone. All video-scoped application reads and admission paths exclude deleted videos. Retain original objects and immutable audit/index records; the confirmation explicitly says this does not release disk space. This avoids breaking historical identities or unowned shared artifacts. No existing user video is deleted during testing.

- [x] Add failing repository/API/frontend regressions for removal, scope isolation, busy guards, idempotence, old URL denial, and admission races.
- [x] Implement atomic deletion and active-video admission in AppRepository; add authenticated DELETE endpoint with409 busy/404 missing/204 success.
- [x] Add current-video delete control and confirmation dialog; clear selection/media/history and select remaining video, handling stale refreshes and failures.
- [x] Verify focused and broader tests, use a temporary uploaded video for browser success/cancel/error flows, then deploy only while8766 is idle. Preserve other projects and all existing videos.

Validation:756 application tests passed6 skipped before final asset-cache regression; final deletion12passed; frontend46passed; deletion and existing workspace browser smoke tests passed. Independent review found a stale last-video response race; test demonstrated RED then GREEN after invalidating the cleared selection. Real UI uploaded only delete-feature-test.mp4, cancelled once then confirmed deletion; original11 videos remain unchanged. Final focused regression details in reports/video-deletion-20261108.md.

Execution uses current dirty checkout and separate baseline copies; no reset, unrelated refactor, or automatic commit. The user's direct request authorizes implementation; UI confirmation controls actual user deletion.
