CREATE TABLE IF NOT EXISTS contract_catalog (
    contract_name TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    schema_digest TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (contract_name, schema_version)
);

CREATE TABLE IF NOT EXISTS contract_fixture_digests (
    fixture_name TEXT PRIMARY KEY,
    contract_name TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    fixture_digest TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (contract_name, schema_version)
        REFERENCES contract_catalog(contract_name, schema_version)
);

CREATE INDEX IF NOT EXISTS idx_contract_fixture_contract
    ON contract_fixture_digests(contract_name, schema_version);
