-- PostgreSQL-only compatibility migration for SQLite's dynamic INTEGER affinity.
-- The media repository stores exact Fraction values as canonical "n/d" text.
ALTER TABLE physical_segments
    ALTER COLUMN timeline_origin_ms TYPE TEXT;

ALTER TABLE original_pts_mappings
    ALTER COLUMN local_ms TYPE TEXT,
    ALTER COLUMN global_ms TYPE TEXT,
    ALTER COLUMN actual_first_decode_pts_ms TYPE TEXT,
    ALTER COLUMN mapping_error_ms TYPE TEXT;
