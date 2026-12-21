"""Тесты analyze_lots.py на синтетических логах в формате t2_market_log.csv."""

import sqlite3
from pathlib import Path

import pandas as pd

import analyze_lots as al

TZ = "Asia/Vladivostok"
FIELDNAMES = ["timestamp", "category", "volume", "unit", "total_lots"]

# Серии и их «штатные» объёмы — как в реальном логе t2_market_log.csv
SERIES_META = {
    "internet_6ГБ": ("internet", 6, "ГБ"),
    "internet_7ГБ": ("internet", 7, "ГБ"),
    "internet_10ГБ": ("internet", 10, "ГБ"),
    "calls_100мин": ("calls", 100, "мин"),
    "sms_50SMS": ("sms", 50, "SMS"),
    "sms_100SMS": ("sms", 100, "SMS"),
}
BASE = {
    "internet_6ГБ": 28000,
    "internet_7ГБ": 23000,
    "internet_10ГБ": 64500,
    "calls_100мин": 29400,
    "sms_50SMS": 15200,
    "sms_100SMS": 5100,
}


def make_log(path: Path, points: list[tuple[pd.Timestamp, dict[str, int]]]) -> Path:
    """Пишет лог в формате market_watch.py из списка (timestamp, {серия: total_lots})."""
    rows = []
    for ts, lots in points:
        for key, total_lots in lots.items():
            category, volume, unit = SERIES_META[key]
            rows.append(
                {
                    "timestamp": ts.isoformat(),
                    "category": category,
                    "volume": volume,
                    "unit": unit,
                    "total_lots": total_lots,
                }
            )
    pd.DataFrame(rows, columns=FIELDNAMES).to_csv(path, index=False, encoding="utf-8")
    return path


def run(tmp_path: Path, points) -> tuple[dict, Path]:
    csv_path = make_log(tmp_path / "log.csv", points)
    db_path = tmp_path / "anomalies.db"
    digest = al.analyze(csv_path, db_path, tmp_path / "digest.json")
    return digest, db_path


def fetch_anomalies(db_path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM anomalies ORDER BY ts_khv, series").fetchall()
    finally:
        conn.close()


def test_midnight_burn_excluded_from_anomalies_and_profile(tmp_path):
    reset_at = pd.Timestamp("2026-12-22 07:00:00", tz=TZ)
    points = []
    for i in range(9):  # 06:40 … 07:20 каждые 5 минут
        ts = reset_at - pd.Timedelta(minutes=20) + pd.Timedelta(minutes=5 * i)
        shift = 1000 if ts >= reset_at else 0
        points.append((ts, {key: value + i - shift for key, value in BASE.items()}))

    digest, db_path = run(tmp_path, points)

    # Падение в 07:00 (полночь МСК) — штатное событие: в anomalies.db не попадает
    assert fetch_anomalies(db_path) == []
    assert digest["anomalies_logged"] == 0
    # В профиле час 7 остался только с обычными шагами +1, без провала -999
    hour7 = [row for row in digest["by_weekday_hour"] if row["hour_khv"] == 7]
    assert hour7, "обычные шаги после сгорания должны остаться в профиле"
    assert {row["median_step"] for row in hour7} == {1.0}
    assert {row["samples"] for row in hour7} == {4}


def test_utc_timestamps_converted_to_khabarovsk(tmp_path):
    # 2026-12-21T21:00:00Z = 2026-12-22 07:00 Хабаровск — полночное сгорание по Москве
    reset_utc = pd.Timestamp("2026-12-21 21:00:00", tz="UTC")
    points = []
    for i, minutes in enumerate([-5, 0, 5, 10]):
        ts = reset_utc + pd.Timedelta(minutes=minutes)
        shift = 1000 if minutes >= 0 else 0
        points.append((ts, {key: value + i - shift for key, value in BASE.items()}))

    digest, db_path = run(tmp_path, points)

    # Если бы часовой пояс не конвертировался, падение в 21:00 попало бы в spike_drop
    assert fetch_anomalies(db_path) == []
    assert {row["hour_khv"] for row in digest["by_weekday_hour"]} == {7}


def test_naive_timestamps_treated_as_khabarovsk(tmp_path):
    start = pd.Timestamp("2026-12-22 06:55:00")  # без смещения пояса
    points = []
    for i in range(4):  # 06:55, 07:00, 07:05, 07:10
        ts = start + pd.Timedelta(minutes=5 * i)
        shift = 1000 if i >= 1 else 0
        points.append((ts, {key: value + i - shift for key, value in BASE.items()}))

    digest, db_path = run(tmp_path, points)

    assert fetch_anomalies(db_path) == []
    assert {row["hour_khv"] for row in digest["by_weekday_hour"]} == {7}


def test_gap_logged_as_anomaly(tmp_path):
    t0 = pd.Timestamp("2026-12-22 11:00:00", tz=TZ)
    points = [
        (t0, dict(BASE)),
        (t0 + pd.Timedelta(minutes=5), {k: v + 10 for k, v in BASE.items()}),
        (t0 + pd.Timedelta(minutes=35), {k: v + 20 for k, v in BASE.items()}),  # дыра 30 минут
        (t0 + pd.Timedelta(minutes=40), {k: v + 30 for k, v in BASE.items()}),
    ]

    digest, db_path = run(tmp_path, points)

    rows = fetch_anomalies(db_path)
    assert digest["anomalies_logged"] == len(BASE)
    assert {row["kind"] for row in rows} == {"gap"}
    assert {row["dt_min"] for row in rows} == {30.0}
    assert {row["series"] for row in rows} == set(BASE)


def test_spike_detected_for_big_series_and_floor_suppresses_small_noise(tmp_path):
    t0 = pd.Timestamp("2026-12-22 12:00:00", tz=TZ)
    points = [(t0 + pd.Timedelta(minutes=5 * i), dict(BASE)) for i in range(6)]
    # На последнем шаге: крупный скачок в internet_10ГБ и мелкий шум (+10) в sms_100SMS
    spike_lots = dict(BASE)
    spike_lots["internet_10ГБ"] = BASE["internet_10ГБ"] + 2000
    spike_lots["sms_100SMS"] = BASE["sms_100SMS"] + 10
    last_ts = t0 + pd.Timedelta(minutes=30)
    points.append((last_ts, spike_lots))

    digest, db_path = run(tmp_path, points)

    rows = fetch_anomalies(db_path)
    assert digest["anomalies_logged"] == 1
    row = rows[0]
    assert (row["series"], row["kind"]) == ("internet_10ГБ", "spike_rise")
    assert row["raw_delta"] == 2000.0
    assert row["hour_khv"] == 12
    assert row["weekday"] == al.WEEKDAYS_RU[last_ts.weekday()]
    assert row["threshold"] == round(BASE["internet_10ГБ"] * 0.0015, 2)

    # Шум +10 в sms_100SMS ниже порога max(15, 0.15%) — остался в профиле
    sms_rows = [
        r for r in digest["by_weekday_hour"]
        if r["series"] == "sms_100SMS" and r["hour_khv"] == 12
    ]
    assert len(sms_rows) == 1
    assert sms_rows[0]["samples"] == 6
    assert sms_rows[0]["median_step"] == 0.0
    assert sms_rows[0]["mean_step"] == round(10 / 6, 2)

    # Скачок internet_10ГБ в профиль не попал: осталось 5 обычных шагов
    inet_rows = [
        r for r in digest["by_weekday_hour"]
        if r["series"] == "internet_10ГБ" and r["hour_khv"] == 12
    ]
    assert inet_rows[0]["samples"] == 5
    assert inet_rows[0]["median_step"] == 0.0


def test_spike_drop_logged(tmp_path):
    t0 = pd.Timestamp("2026-12-22 15:00:00", tz=TZ)
    points = [(t0 + pd.Timedelta(minutes=5 * i), dict(BASE)) for i in range(4)]
    drop_lots = dict(BASE)
    drop_lots["calls_100мин"] = BASE["calls_100мин"] - 500
    points.append((t0 + pd.Timedelta(minutes=20), drop_lots))

    digest, db_path = run(tmp_path, points)

    rows = fetch_anomalies(db_path)
    assert digest["anomalies_logged"] == 1
    assert [(r["series"], r["kind"], r["raw_delta"]) for r in rows] == [
        ("calls_100мин", "spike_drop", -500.0)
    ]


def test_rerun_does_not_duplicate_anomalies(tmp_path):
    t0 = pd.Timestamp("2026-12-22 16:00:00", tz=TZ)
    points = [
        (t0 + pd.Timedelta(minutes=5 * i), dict(BASE)) for i in range(6)
    ] + [
        (t0 + pd.Timedelta(minutes=55), dict(BASE)),  # пропуск сбора 30 минут
        (t0 + pd.Timedelta(minutes=60), {k: v + 3000 for k, v in BASE.items()}),  # скачок
    ]
    csv_path = make_log(tmp_path / "log.csv", points)
    db_path = tmp_path / "anomalies.db"

    first = al.analyze(csv_path, db_path, tmp_path / "digest.json")
    second = al.analyze(csv_path, db_path, tmp_path / "digest.json")

    expected = len(BASE) * 2  # gap + spike_rise на каждую серию
    assert first["anomalies_logged"] == second["anomalies_logged"] == expected
    assert len(fetch_anomalies(db_path)) == expected


def test_sustained_drop_detected_as_segment(tmp_path):
    t0 = pd.Timestamp("2026-12-22 13:00:00", tz=TZ)
    points = [
        (t0 + pd.Timedelta(minutes=5 * i), {k: v - 200 * i for k, v in BASE.items()})
        for i in range(15)  # 15 снимков по 5 минут = 70 минут ровного снижения
    ]

    digest, db_path = run(tmp_path, points)

    assert fetch_anomalies(db_path) == []  # ровное снижение — не аномалия
    assert len(digest["segments"]) == len(BASE)
    seg = next(s for s in digest["segments"] if s["series"] == "internet_10ГБ")
    assert seg["date_khv"] == "2026-12-22"
    assert seg["weekday"] == al.WEEKDAYS_RU[t0.weekday()]
    assert seg["start_khv"] == "13:05"
    assert seg["end_khv"] == "14:10"
    assert seg["duration_min"] == 65
    assert seg["net_drop"] == -2800
    assert seg["drop_pct"] == round(2800 / (BASE["internet_10ГБ"] - 200) * 100, 3)


def test_reset_splits_segment_into_two(tmp_path):
    levels = ["internet_6ГБ", "internet_7ГБ", "internet_10ГБ"]
    start = pd.Timestamp("2026-12-22 05:40:00", tz=TZ)
    reset_at = pd.Timestamp("2026-12-22 07:05:00", tz=TZ)

    level = {k: BASE[k] for k in levels}
    points = []
    for i in range(33):  # 05:40 … 08:20 каждые 5 минут, ровное снижение -150 за шаг
        ts = start + pd.Timedelta(minutes=5 * i)
        if i > 0:
            level = {k: v - 150 for k, v in level.items()}
        lots = dict(level)
        if ts == reset_at:  # штатное сгорание: сверху минус 1000 (07:00-07:10 — окно сброса)
            lots = {k: v - 1000 for k, v in lots.items()}
            level = dict(lots)
        points.append((ts, lots))

    digest, db_path = run(tmp_path, points)

    assert fetch_anomalies(db_path) == []
    assert len(digest["segments"]) == len(levels) * 2  # до сброса и после — раздельно

    segs = [s for s in digest["segments"] if s["series"] == "internet_10ГБ"]
    before, after = segs
    # Шаги 07:00, 07:05 и 07:10 попадают под правило сброса (час 7, минута <= 10,
    # дельта < 0), поэтому участок «до» закрывается на 06:55, а «после» начинается 07:15
    assert (before["start_khv"], before["end_khv"]) == ("05:45", "06:55")
    assert before["duration_min"] == 70
    assert before["net_drop"] == -2250  # 15 шагов по -150 (включая start_idx)
    assert (after["start_khv"], after["end_khv"]) == ("07:15", "08:20")
    assert after["duration_min"] == 65
    assert after["net_drop"] == -2100
    assert after["drop_pct"] == round(2100 / 60650 * 100, 3)
    # Ни один участок не пересекает сброс (07:00-07:10)
    assert all(s["end_khv"] <= "06:55" or s["start_khv"] >= "07:15" for s in digest["segments"])


def test_gap_splits_segment_into_two(tmp_path):
    levels = ["internet_6ГБ", "internet_7ГБ", "internet_10ГБ"]
    t0 = pd.Timestamp("2026-12-22 09:30:00", tz=TZ)
    gap_ts = t0 + pd.Timedelta(minutes=110)  # 11:20, дыра 35 минут после 10:45

    level = {k: BASE[k] for k in levels}
    points = []
    for i in range(16):  # 09:30 … 10:45
        if i > 0:
            level = {k: v - 150 for k, v in level.items()}
        points.append((t0 + pd.Timedelta(minutes=5 * i), dict(level)))
    level = {k: v - 150 for k, v in level.items()}
    points.append((gap_ts, dict(level)))  # строка-пропуск, дельта за неё не считается
    for j in range(1, 17):  # 11:25 … 12:40
        level = {k: v - 150 for k, v in level.items()}
        points.append((gap_ts + pd.Timedelta(minutes=5 * j), dict(level)))

    digest, db_path = run(tmp_path, points)

    rows = fetch_anomalies(db_path)
    assert {row["kind"] for row in rows} == {"gap"}
    assert len(rows) == len(levels)
    assert len(digest["segments"]) == len(levels) * 2  # до пропуска и после — раздельно

    segs = [s for s in digest["segments"] if s["series"] == "internet_10ГБ"]
    before, after = segs
    assert (before["start_khv"], before["end_khv"]) == ("09:35", "10:45")
    assert before["duration_min"] == 70
    assert before["net_drop"] == -2250
    assert (after["start_khv"], after["end_khv"]) == ("11:20", "12:40")
    assert after["duration_min"] == 80
    assert after["net_drop"] == -2400
    assert after["drop_pct"] == round(2400 / 62100 * 100, 3)
    # Ни один участок не пересекает пропуск 10:45–11:20
    assert all(s["end_khv"] <= "10:45" or s["start_khv"] >= "11:20" for s in digest["segments"])


def test_short_drop_not_reported(tmp_path):
    levels = ["internet_6ГБ", "internet_7ГБ", "internet_10ГБ"]
    t0 = pd.Timestamp("2026-12-22 10:00:00", tz=TZ)
    points = [
        (t0 + pd.Timedelta(minutes=5 * i), {k: BASE[k] - 150 * i for k in levels})
        for i in range(10)  # снижение всего 40 минут (< MIN_DURATION_MIN)
    ]

    digest, db_path = run(tmp_path, points)

    assert fetch_anomalies(db_path) == []
    assert digest["segments"] == []


def test_shallow_drop_not_reported(tmp_path):
    levels = ["internet_6ГБ", "internet_10ГБ", "calls_100мин"]
    t0 = pd.Timestamp("2026-12-22 10:00:00", tz=TZ)
    points = [
        (t0 + pd.Timedelta(minutes=5 * i), {k: BASE[k] - 5 * i for k in levels})
        for i in range(14)  # 65 минут, но падение ~0,1–0,23% (< MIN_DROP_PCT = 0.25%)
    ]

    digest, db_path = run(tmp_path, points)

    assert fetch_anomalies(db_path) == []
    assert digest["segments"] == []


def test_weekday_hour_profile_uses_median(tmp_path):
    day1 = pd.Timestamp("2026-12-22 13:55:00", tz=TZ)
    day2 = pd.Timestamp("2026-12-29 13:55:00", tz=TZ)
    assert day1.weekday() == day2.weekday()  # два одинаковых дня недели подряд

    def lots(sms100: int) -> dict[str, int]:
        result = dict(BASE)
        result["sms_100SMS"] = sms100
        return result

    points = [
        (day1, lots(5000)),
        (day1 + pd.Timedelta(minutes=5), lots(5002)),
        (day1 + pd.Timedelta(minutes=10), lots(5004)),
        (day1 + pd.Timedelta(minutes=15), lots(5016)),  # +12: шум, но ниже порога 15
        (day2, lots(5018)),
        (day2 + pd.Timedelta(minutes=5), lots(5020)),
        (day2 + pd.Timedelta(minutes=10), lots(5022)),
        (day2 + pd.Timedelta(minutes=15), lots(5024)),
    ]

    digest, db_path = run(tmp_path, points)

    # Между двумя вторниками — недельный разрыв, поэтому в anomalies только gap;
    # выброс +12 в sms_100SMS ниже порога 15 и скачком не считается
    rows = fetch_anomalies(db_path)
    assert {row["kind"] for row in rows} == {"gap"}
    assert len(rows) == len(BASE)
    rows = [
        row for row in digest["by_weekday_hour"]
        if row["series"] == "sms_100SMS" and row["hour_khv"] == 14
    ]
    assert len(rows) == 1  # оба дня недели свернулись в одну строку профиля
    row = rows[0]
    assert row["weekday"] == al.WEEKDAYS_RU[day1.weekday()]
    assert row["samples"] == 6
    assert row["median_step"] == 2.0
    assert row["mean_step"] == round((2 * 5 + 12) / 6, 2)  # медиана устойчива к выбросу +12
