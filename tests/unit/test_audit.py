import pytest

from data_pipeline.audit.__main__ import main
from data_pipeline.audit.review import render_issue, review
from data_pipeline.audit.sampling import draw_sample, human_hours, n_loggers
from data_pipeline.audit.store import AUDIT_COLUMNS, append_audit, load_audit, load_sample, save_sample
from data_pipeline.audit.summary import summarize, to_markdown, wilson_interval


def make_record(issue_id, source, hours, author="a1"):
    return {
        "source": source,
        "issue_id": issue_id,
        "worklogs": [
            {
                "author_hash": author,
                "author_bot_name": None,
                "seconds": int(hours * 3600),
                "started": "2024-01-02T00:00:00",
                "comment": "",
            }
        ],
    }


TIER_HOURS = {"XS": 1.0, "S": 3.0, "M": 6.0, "L": 12.0, "XL": 40.0}


def make_pool(sources=("apache", "mariadb"), per_tier=50):
    records = []
    for source in sources:
        for tier, hours in TIER_HOURS.items():
            for i in range(per_tier):
                records.append(make_record(f"{source}-{tier}-{i}", source, hours))
    return records


def test_human_hours_ignores_bots():
    record = {
        "worklogs": [
            {"author_hash": "h1", "author_bot_name": None, "seconds": 3600},
            {"author_hash": "h2", "author_bot_name": "jenkins", "seconds": 7200},
        ]
    }
    assert human_hours(record) == 1.0


def test_n_loggers_counts_distinct_human_hashes():
    record = {
        "worklogs": [
            {"author_hash": "h1", "author_bot_name": None, "seconds": 60},
            {"author_hash": "h1", "author_bot_name": None, "seconds": 60},
            {"author_hash": "h2", "author_bot_name": None, "seconds": 60},
            {"author_hash": "h3", "author_bot_name": "bot", "seconds": 60},
        ]
    }
    assert n_loggers(record) == 2


def test_draw_sample_is_stratified():
    sample = draw_sample(make_pool(), per_source=100)
    assert len(sample) == 200
    counts: dict[tuple[str, str], int] = {}
    for entry in sample:
        key = (entry["source"], entry["tier"])
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 10
    assert set(counts.values()) == {20}


def test_draw_sample_seed_determinism():
    pool = make_pool()
    assert draw_sample(pool) == draw_sample(list(reversed(pool)))
    assert draw_sample(pool, seed=1) != draw_sample(pool, seed=2)


def test_ineligible_rows_never_sampled():
    pool = make_pool(sources=("apache",), per_tier=5)
    pool.append(make_record("tiny", "apache", 0.1))
    pool.append(make_record("huge", "apache", 100.0))
    ids = {entry["issue_id"] for entry in draw_sample(pool, per_source=100)}
    assert "tiny" not in ids
    assert "huge" not in ids


def test_shortfall_filled_from_other_tiers():
    records = [make_record(f"xs-{i}", "apache", 1.0) for i in range(110)]
    records += [make_record(f"xl-{i}", "apache", 40.0) for i in range(5)]
    sample = draw_sample(records, per_source=100)
    assert len(sample) == 100
    assert sum(1 for e in sample if e["tier"] == "XL") == 5


def test_small_source_takes_all():
    records = [make_record(f"r-{i}", "apache", 1.0 + (i % 5)) for i in range(30)]
    assert len(draw_sample(records, per_source=100)) == 30


def scripted(answers):
    queue = iter(answers)
    return lambda prompt: next(queue)


def three_issue_setup():
    records = [make_record(f"i-{n}", "apache", 1.0 + n) for n in range(3)]
    records[0]["title"] = "first"
    records[0]["description"] = "d" * 2000
    sample = draw_sample(records)
    return sample, {r["issue_id"]: r for r in records}


def test_review_session_and_resume(tmp_path):
    sample, by_id = three_issue_setup()
    audit_path = tmp_path / "audit.csv"
    written = review(
        sample,
        by_id,
        audit_path,
        "tester",
        input_fn=scripted(["x", "o", "", "s", "9", "3", "late log", "q"]),
        output_fn=lambda text: None,
    )
    assert written == 2
    rows = load_audit(audit_path)
    assert [r["verdict"] for r in rows] == ["ok", "suspicious"]
    assert rows[0]["reason"] == ""
    assert rows[1]["reason"] == "partial-log"
    assert rows[1]["note"] == "late log"
    assert rows[1]["auditor"] == "tester"
    second = review(
        sample,
        by_id,
        audit_path,
        "tester",
        input_fn=scripted(["w", "1", ""]),
        output_fn=lambda text: None,
    )
    assert second == 1
    rows = load_audit(audit_path)
    assert [r["issue_id"] for r in rows] == [e["issue_id"] for e in sample]
    assert rows[2]["reason"] == "bot"


def test_review_skip_writes_nothing(tmp_path):
    sample, by_id = three_issue_setup()
    audit_path = tmp_path / "audit.csv"
    written = review(
        sample[:1],
        by_id,
        audit_path,
        "tester",
        input_fn=scripted(["k"]),
        output_fn=lambda text: None,
    )
    assert written == 0
    assert load_audit(audit_path) == []


def test_render_issue_shows_worklogs_and_truncates():
    record = make_record("i-1", "apache", 1.5)
    record["title"] = "Fix bug"
    record["description"] = "x" * 1600
    record["worklogs"].append(
        {
            "author_hash": None,
            "author_bot_name": "jenkins",
            "seconds": 1800,
            "started": "2024-03-04T10:00",
            "comment": "auto",
        }
    )
    entry = draw_sample([record])[0]
    text = render_issue(record, entry)
    assert "Fix bug" in text
    assert "x" * 1500 + "…" in text
    assert "BOT:jenkins  0.50 h  2024-03-04  auto" in text
    assert "a1  1.50 h  2024-01-02" in text


def test_append_audit_rejects_wrong_keys(tmp_path):
    with pytest.raises(ValueError):
        append_audit({"issue_id": "x"}, tmp_path / "audit.csv")


def test_audit_header_written_once(tmp_path):
    path = tmp_path / "audit.csv"
    row = {column: "" for column in AUDIT_COLUMNS}
    append_audit(row, path)
    append_audit(row, path)
    assert path.read_text().count("issue_id") == 1


def test_sample_roundtrip(tmp_path):
    entries = draw_sample(make_pool(per_tier=3), per_source=10)
    path = tmp_path / "audit" / "sample.jsonl"
    save_sample(entries, path)
    assert load_sample(path) == entries


def test_wilson_interval():
    low, high = wilson_interval(20, 100)
    assert low == pytest.approx(0.1334, abs=1e-3)
    assert high == pytest.approx(0.2888, abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_summarize_noise_rate_and_all_row():
    rows = [{"source": "apache", "verdict": "ok", "reason": ""} for _ in range(3)]
    rows.append({"source": "apache", "verdict": "suspicious", "reason": "partial-log"})
    rows.append({"source": "apache", "verdict": "wrong", "reason": "bot"})
    summary = summarize(rows)
    assert [row["source"] for row in summary] == ["apache", "all"]
    apache = summary[0]
    assert apache["n"] == 5
    assert apache["noise_rate"] == 0.4
    assert apache["reason_partial-log"] == 1
    assert apache["reason_bot"] == 1
    assert "apache" in to_markdown(summary)


def test_sample_command_refuses_overwrite(tmp_path, capsys):
    sample_path = tmp_path / "audit" / "sample.jsonl"
    sample_path.parent.mkdir(parents=True)
    sample_path.write_text("frozen\n")
    assert main(["sample", "--data-dir", str(tmp_path)]) == 1
    assert sample_path.read_text() == "frozen\n"
    assert main(["sample", "--data-dir", str(tmp_path), "--force"]) == 0
    assert sample_path.read_text() == ""
