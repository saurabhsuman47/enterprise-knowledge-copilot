-- Run once on the M1 database. Fresh installations use scripts.init_db.
BEGIN;

CREATE EXTENSION IF NOT EXISTS btree_gist;

ALTER TABLE document_chunks
    ADD COLUMN page_number integer,
    ADD COLUMN token_count integer;

-- If 001 was applied before source offsets were added, run only this statement.
ALTER TABLE document_chunks
    ADD COLUMN start_char integer,
    ADD COLUMN end_char integer,
    ADD CONSTRAINT document_chunks_valid_offsets CHECK (
        (start_char IS NULL AND end_char IS NULL) OR
        (start_char IS NOT NULL AND end_char IS NOT NULL AND start_char >= 0
         AND end_char = start_char + char_length(content))
    );

ALTER TABLE documents
    ADD COLUMN logical_document_id uuid,
    ADD COLUMN version integer NOT NULL DEFAULT 1,
    ADD COLUMN effective_from timestamptz,
    ADD COLUMN effective_to timestamptz;

-- Each M1 upload starts its own history, even if filenames repeat.
UPDATE documents
SET logical_document_id = id,
    effective_from = created_at;

ALTER TABLE documents
    ALTER COLUMN logical_document_id SET NOT NULL,
    ALTER COLUMN logical_document_id SET DEFAULT gen_random_uuid(),
    ALTER COLUMN effective_from SET NOT NULL,
    ALTER COLUMN effective_from SET DEFAULT now(),
    ADD CONSTRAINT documents_positive_version CHECK (version >= 1),
    ADD CONSTRAINT documents_valid_period CHECK (effective_to > effective_from),
    ADD CONSTRAINT documents_logical_version UNIQUE (logical_document_id, version),
    ADD CONSTRAINT documents_no_overlap EXCLUDE USING gist (
        logical_document_id WITH =,
        tstzrange(effective_from, effective_to, '[)') WITH &&
    );

CREATE FUNCTION prevent_document_id_change() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Document revision ID is immutable' USING ERRCODE = '23514';
END;
$$;

CREATE TRIGGER documents_immutable_id
BEFORE UPDATE OF id ON documents
FOR EACH ROW WHEN (OLD.id IS DISTINCT FROM NEW.id)
EXECUTE FUNCTION prevent_document_id_change();

COMMIT;
