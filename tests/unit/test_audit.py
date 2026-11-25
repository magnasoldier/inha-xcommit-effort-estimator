from data_pipeline.audit.sampling import draw_sample, human_hours, n_loggers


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
