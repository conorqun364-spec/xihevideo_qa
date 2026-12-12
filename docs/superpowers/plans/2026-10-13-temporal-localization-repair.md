# Temporal Localization Repair

The user requested diagnosis and repair of inaccurate first-occurrence answers,
including a same-source comparison with XiHeRAG. Existing changes are retained.

Confirmed reproduction: video `3f8c54e8ff574a5c8beb5e3a75838a6d` changes from a
green square at 2.9 seconds to a red square at 3.0 seconds. Current evidence only
contains visual samples at 0, 2 and 4 seconds. A successful match at 4 seconds
bypasses source refinement and is rounded into an unsupported 4-5 second onset.

Implementation within the authorized repair:

1. Check actual dependency health without interpreting configured/unchecked as
   an unloaded model. Bound remote checks and keep UI responsive.
2. For temporal visual questions, inspect source frames before accepting an
   existing sparse match. Preserve original PTS and immutable query artifacts.
   Bound decoded duration/frame count and distinct images; disclose truncation.
3. Rank first-occurrence candidates chronologically without dropping an earlier
   valid candidate because a later candidate has a higher similarity score.
4. Distinguish exact source-frame observation time from precise event onset.
   Confirm first appearance only after independent inspection of every earlier
   distinct frame when complete source-frame coverage is audited. Otherwise
   state earliest verified observation and keep first-boundary uncertainty.
5. Compare the same source in XiHeRAG in an isolated output/index context. Do not
   edit its repository or existing index; report exact scope of the comparison.
6. Run regression, actual media/model requests, history replay and browser
   checks; restart the project and retain the original video and history.

No model-specific/color-specific recognition shortcuts, fabricated timestamps,
removed evidence gates, or edits to the three pre-existing user-owned files.
