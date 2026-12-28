"""Модульні тести для перевірки компонентів RAG-системи."""
import config
from step2_chunk import parse_document, clean_heading, slugify, chunk_document
from step4_retrieve import parse_query, is_relevant
from step5_generate import cited_numbers


def test_parse_document_valid():
    sample = "\n".join([
        "---",
        "title: Test Sheet",
        "slug: test-sheet",
        "url: https://example.org",
        "---",
        "",
        "## Section One",
        "Text content here.",
    ])
    meta, body = parse_document(sample)
    assert meta["slug"] == "test-sheet"
    assert "## Section One" in body


def test_clean_heading_and_slugify():
    assert clean_heading("Use [Argon2id](https://example.org) `now`") == "Use Argon2id now"
    assert slugify("Cross Site Scripting (XSS)") == "cross-site-scripting-xss"


def test_chunk_document_preserves_code_and_metadata():
    sample = "\n".join([
        "---",
        "title: SQL Injection",
        "slug: sql-injection",
        "url: https://example.org",
        "topic: injection",
        "---",
        "",
        "## Defense",
        "Use parameterized queries:",
        "",
        "```python",
        "cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))",
        "```",
    ])
    chunks = chunk_document(sample)
    assert len(chunks) >= 1
    assert chunks[0]["metadata"]["doc"] == "sql-injection"
    assert chunks[0]["metadata"]["has_code"] is True
    assert chunks[0]["metadata"]["url"] == "https://example.org#defense"


def test_parse_query_mentions():
    docs = {"password-storage": "Password Storage Cheat Sheet", "xss-prevention": "XSS Prevention"}
    clean_q, chosen = parse_query("@password-storage How to hash passwords?", docs)
    assert clean_q == "How to hash passwords?"
    assert chosen == ["password-storage"]


def test_relevance_threshold():
    low_hits = [{"similarity": config.MIN_SIMILARITY - 0.1}]
    high_hits = [{"similarity": config.MIN_SIMILARITY + 0.1}]
    assert is_relevant(low_hits) is False
    assert is_relevant(high_hits) is True


def test_cited_numbers_ignores_code():
    response = "Use Argon2id [1] with salt. Array example: `arr[4]`."
    assert cited_numbers(response) == [1]

