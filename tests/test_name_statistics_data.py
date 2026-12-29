# ruff: noqa: SLF001
"""Invariants for the corpus-derived positional asset.

given_position.csv is generated offline by scripts/generate_name_statistics.py
from the wainshine 120W Han-name corpus plus the in-house byline hyphen-mining
supplement; the scorer looks syllables up through norm_light. These tests guard
the generator/lookup contract and the measured properties the 3-token feature
operating point was calibrated against.
"""

import gzip

from sinonym import resources
from sinonym.resources import open_csv_reader
from sinonym.services import order_prior, source_repairs, surname_first_words, token_order_prior


def test_compressed_tables_resolve_columns_by_name(monkeypatch):
    """Accept reordered and unused columns, blank rows and quoted CSV fields."""
    tables = {
        "token_role_prior.csv.gz": 'role,unused,token\n\nsurname,0,"a,b"\n',
        "glued_initial_prefixes.csv.gz": "block_undotted,prefix,block_dotted\n\nno,xy,yes\n",
        "surname_first_words.csv.gz": "unused,word\n\n0,abc\n",
        "two_token_order_prior.csv.gz": "b,n_ab,n_ba,a\n\ny,20.0,80.0,x\nb,79,21,a\nd,0,99,c\n",
    }
    monkeypatch.setattr(resources, "read_bytes", lambda name: gzip.compress(tables[name].encode()))
    # Bypass the process caches so the fixture cannot affect other tests.
    assert token_order_prior._roles.__wrapped__() == {"a,b": "surname"}
    assert source_repairs._glued_prefixes.__wrapped__() == {"xy": ("yes", "no")}
    assert surname_first_words._words.__wrapped__() == frozenset({"abc"})
    assert order_prior._table.__wrapped__() == {("x", "y"): ("ba", 0.8, 100)}


def test_given_position_keys_match_lookup_normalization(detector):
    """Every positional key must be a norm_light fixed point (scorer-reachable)."""
    data = detector._data
    keys = set(data.given_initial_log_probabilities) | set(data.given_final_log_probabilities)
    assert len(keys) > 300
    unstable = [key for key in keys if detector._normalizer.norm_light(key) != key]
    assert unstable == []


def test_given_position_includes_byline_supplement():
    """Non-pinyin romanizations must be covered via the byline supplement rows."""
    rows = {row["syllable"]: row for row in open_csv_reader("given_position.csv")}
    assert any(row["source"] == "byline" for row in rows.values())
    # kung cannot be produced by pypinyin; it comes from the byline supplement
    assert rows["kung"]["source"] == "byline"


def test_given_position_scale(detector):
    """Positional counts must stay at corpus scale (deadband calibrated to it)."""
    total = sum(int(row["initial_count"]) for row in open_csv_reader("given_position.csv"))
    assert total == 1_927_487
