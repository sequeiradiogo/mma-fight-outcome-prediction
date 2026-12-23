"""db/ingest_mdabbert.py must only ever write the career-aggregate DB (ufc_v2.db)."""

import sys

import pytest

import config
from db import ingest_mdabbert


def test_defaults_are_master_csv_and_ufc_v2(monkeypatch):
    calls = []
    monkeypatch.setattr(ingest_mdabbert, "ingest", lambda csv, db: calls.append((csv, db)))
    monkeypatch.setattr(sys, "argv", ["ingest_mdabbert.py"])
    ingest_mdabbert.main()
    assert calls == [(config.CSV_MASTER, config.DB_V1_PATH)]
    assert config.DB_V1_PATH != config.DB_UFCSTATS_PATH


def test_refuses_to_overwrite_the_ufcstats_db(tmp_path, monkeypatch):
    # A stand-in path: a regression here must not be able to touch the real DB.
    fake = tmp_path / "ufc_ufcstats.db"
    fake.write_bytes(b"raw data")
    monkeypatch.setattr(ingest_mdabbert, "DB_UFCSTATS_PATH", fake)
    with pytest.raises(ValueError, match="UFCStats"):
        ingest_mdabbert.ingest(tmp_path / "missing.csv", fake)
    assert fake.read_bytes() == b"raw data"
