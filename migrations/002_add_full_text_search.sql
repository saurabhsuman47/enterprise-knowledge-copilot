-- Run on the application database in pgAdmin's Query Tool.
-- Both indexing and queries use the English text search configuration.
BEGIN;

ALTER TABLE document_chunks
    ADD COLUMN search_vector tsvector
    GENERATED ALWAYS AS (
        to_tsvector('pg_catalog.english'::regconfig, content)
    ) STORED NOT NULL;

CREATE INDEX document_chunks_search_vector_idx
    ON document_chunks USING gin (search_vector);

COMMIT;

-- Example query:
-- SELECT id, content
-- FROM document_chunks
-- WHERE search_vector @@ websearch_to_tsquery('pg_catalog.english', 'unused leave');
