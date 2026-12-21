"""Разбор лога биржи t2 (t2_market_log.csv).

Все расчёты идут в поясе Хабаровска (Asia/Vladivostok, UTC+10):
- нетипичные скачки и пропуски сбора складываются в отдельную БД anomalies.db
  (INSERT OR IGNORE по ключу (ts_khv, series, kind) — повторный прогон не плодит дубли);
- на каждый файл ищутся устойчивые участки снижения лотов (segments);
- профиль шага считается по (серия, день недели, час) через медиану;
- сводка пишется в lots_digest.json.
"""

import argparse
import json
import re
import sqlite3
from pathlib import Path

import pandas as pd

TZ = "Asia/Vladivostok"
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "t2_market_log.csv"
ANOMALIES_DB = BASE_DIR / "anomalies.db"
DIGEST_PATH = BASE_DIR / "lots_digest.json"

SMOOTH_WINDOW = 4       # 4 шага по 5 мин = 20 мин сглаживания
MIN_DURATION_MIN = 60   # минимальная длина устойчивого снижения
MIN_DROP_PCT = 0.25     # минимальная глубина снижения, %
MAX_GAP_MIN = 15        # всё длиннее уходит в anomalies как пропуск
MAD_MULT = 6.0          # чувствительность детектора скачков
MIN_ANOMALY_LOTS = 15   # нижний порог шума для мелких категорий
MIN_ANOMALY_PCT = 0.15  # нижний порог в % от total_lots

WEEKDAYS_RU = {
    0: "Пн",
    1: "Вт",
    2: "Ср",
    3: "Чт",
    4: "Пт",
    5: "Сб",
    6: "Вс",
}

REQUIRED_COLUMNS = ("timestamp", "category", "volume", "unit", "total_lots")
PROFILE_COLUMNS = ["series", "weekday", "hour_khv", "median_step", "mean_step", "samples"]

# Смещение пояса в конце ISO-строки: Z, +10:00, +1000, -03.
_TZ_SUFFIX_RE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")


def init_anomalies_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS anomalies (
            ts_khv TEXT NOT NULL,
            series TEXT NOT NULL,
            weekday TEXT NOT NULL,
            hour_khv INTEGER NOT NULL,
            kind TEXT NOT NULL,
            dt_min REAL,
            prev_lots INTEGER,
            total_lots INTEGER,
            raw_delta REAL,
            delta_pct REAL,
            threshold REAL,
            PRIMARY KEY (ts_khv, series, kind)
        )
        """
    )
    conn.commit()
    return conn


def parse_timestamps(raw: pd.Series) -> pd.Series:
    """Приводит timestamp'ы к Хабаровску.

    Со смещением пояса (как пишет market_watch.py) — конвертирует в TZ,
    без смещения — считает время локальным хабаровским.
    """
    text = raw.astype(str).str.strip()
    if text.str.contains(_TZ_SUFFIX_RE.pattern, regex=True).all():
        return pd.to_datetime(text, utc=True, format="ISO8601").dt.tz_convert(TZ)
    return pd.to_datetime(text, format="ISO8601").dt.tz_localize(TZ)


def load_log(csv_path: Path) -> pd.DataFrame:
    """Читает CSV-лог снимков и добавляет колонки ts (по Хабаровску) и series."""
    df = pd.read_csv(csv_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise RuntimeError(f"В {csv_path} не хватает колонок: {', '.join(missing)}")
    if df.empty:
        raise RuntimeError(f"В {csv_path} нет ни одного снимка")

    df["ts"] = parse_timestamps(df["timestamp"])
    df["series"] = df["category"] + "_" + df["volume"].astype(str) + df["unit"]
    return df.sort_values(["series", "ts"]).reset_index(drop=True)


def find_drop_segments(series: str, g: pd.DataFrame) -> list[dict]:
    """Выделяет устойчивые участки снижения (закрывает и хвост в конце файла).

    Строки is_reset (сгорание 07:00-07:10) и is_gap (пропуск сбора) разрывают
    участок: отрезки до и после разрыва считаются раздельно.
    """
    segments: list[dict] = []
    in_drop = False
    start_idx = None
    n = len(g)

    for i in range(n + 1):
        # Сгорание и пропуск сбора принудительно закрывают текущий сегмент, иначе
        # rolling(4, min_periods=2) перешагивает через NaN и склеивает участки до/после разрыва
        breaker = i < n and (bool(g.loc[i, "is_reset"]) or bool(g.loc[i, "is_gap"]))
        falling = (
            i < n
            and not breaker
            and pd.notna(g.loc[i, "smooth_delta"])
            and g.loc[i, "smooth_delta"] < 0
        )
        if falling and not in_drop:
            in_drop = True
            start_idx = max(0, i - 1)
        elif not falling and in_drop:
            end_idx = i - 1
            in_drop = False
            dur = (g.loc[end_idx, "ts"] - g.loc[start_idx, "ts"]).total_seconds() / 60.0
            drop = g.loc[start_idx:end_idx, "clean_delta"].sum()
            base = g.loc[start_idx, "total_lots"]
            drop_pct = abs(drop) / base * 100.0 if base else 0.0
            if dur >= MIN_DURATION_MIN and drop < 0 and drop_pct >= MIN_DROP_PCT:
                st = g.loc[start_idx, "ts"]
                en = g.loc[end_idx, "ts"]
                segments.append(
                    {
                        "series": series,
                        "date_khv": st.strftime("%Y-%m-%d"),
                        "weekday": WEEKDAYS_RU[int(st.weekday())],
                        "start_khv": st.strftime("%H:%M"),
                        "end_khv": en.strftime("%H:%M"),
                        "duration_min": int(round(dur)),
                        "net_drop": int(round(drop)),
                        "drop_pct": round(drop_pct, 3),
                    }
                )

    return segments


def process_series(series: str, g: pd.DataFrame) -> tuple[pd.DataFrame, list[dict], list[tuple]]:
    """Считает шаги одной серии: помечает сгорание/пропуски/скачки, ищет участки снижения."""
    g = g.copy().reset_index(drop=True)
    g["prev_lots"] = g["total_lots"].shift(1)
    g["dt_min"] = g["ts"].diff().dt.total_seconds() / 60.0
    g["raw_delta"] = g["total_lots"].diff()
    g["delta_pct"] = g["raw_delta"].abs() / g["prev_lots"].where(g["prev_lots"] > 0) * 100.0

    # Штатное сгорание лотов (00:00-00:10 МСК = 07:00-07:10 Хабаровск)
    is_reset = (
        (g["ts"].dt.hour == 7)
        & (g["ts"].dt.minute <= 10)
        & (g["raw_delta"] < 0)
    )
    is_gap = g["dt_min"] > MAX_GAP_MIN
    # Флаги нужны find_drop_segments: сгорание и пропуск разрывают участок снижения
    g["is_reset"] = is_reset
    g["is_gap"] = is_gap

    normal_deltas = g.loc[~is_reset & ~is_gap, "raw_delta"].dropna()
    med = float(normal_deltas.median()) if not normal_deltas.empty else 0.0
    mad = float((normal_deltas - med).abs().median()) if not normal_deltas.empty else 0.0
    robust_sigma = 1.4826 * mad

    # Порог аномалии для каждой строки с учётом размера категории
    floor = (g["prev_lots"] * (MIN_ANOMALY_PCT / 100.0)).clip(lower=MIN_ANOMALY_LOTS)
    g["threshold"] = floor.clip(lower=MAD_MULT * robust_sigma)
    is_spike = (
        ~is_reset
        & ~is_gap
        & g["raw_delta"].notna()
        & ((g["raw_delta"] - med).abs() > g["threshold"])
    )

    # Собираем аномалии для отдельной БД (повторный прогон не плодит дубли)
    anomalies: list[tuple] = []
    for idx in g.index[is_gap | is_spike]:
        row = g.loc[idx]
        if is_gap.loc[idx]:
            kind = "gap"
        else:
            kind = "spike_drop" if row["raw_delta"] < 0 else "spike_rise"
        anomalies.append(
            (
                row["ts"].isoformat(),
                series,
                WEEKDAYS_RU[int(row["ts"].weekday())],
                int(row["ts"].hour),
                kind,
                None if pd.isna(row["dt_min"]) else round(float(row["dt_min"]), 2),
                None if pd.isna(row["prev_lots"]) else int(row["prev_lots"]),
                int(row["total_lots"]),
                None if pd.isna(row["raw_delta"]) else float(row["raw_delta"]),
                None if pd.isna(row["delta_pct"]) else round(float(row["delta_pct"]), 4),
                None if pd.isna(row["threshold"]) else round(float(row["threshold"]), 2),
            )
        )

    # Очищенный ряд только из обычных интервалов
    g["clean_delta"] = g["raw_delta"].where(~is_reset & ~is_gap & ~is_spike)
    g["smooth_delta"] = g["clean_delta"].rolling(SMOOTH_WINDOW, min_periods=2).mean()

    segments = find_drop_segments(series, g)
    return g, segments, anomalies


def hourly_rows(g: pd.DataFrame) -> pd.DataFrame:
    """Обычные шаги серии (без сгорания, пропусков и скачков) с разметкой день/час по Хабаровску."""
    valid = g.dropna(subset=["clean_delta"]).copy()
    valid["weekday_num"] = valid["ts"].dt.day_of_week
    valid["weekday"] = valid["weekday_num"].map(WEEKDAYS_RU)
    valid["hour_khv"] = valid["ts"].dt.hour
    return valid


def build_weekday_hour_profile(hourly_parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Профиль шага по (серия, день недели, час) через медиану."""
    if not hourly_parts:
        return pd.DataFrame(columns=PROFILE_COLUMNS)

    hourly = pd.concat(hourly_parts, ignore_index=True)
    profile = (
        hourly.groupby(["series", "weekday_num", "weekday", "hour_khv"])["clean_delta"]
        .agg(median_step="median", mean_step="mean", samples="count")
        .reset_index()
        .sort_values(["series", "weekday_num", "hour_khv"])
        .drop(columns=["weekday_num"])
    )
    profile["median_step"] = profile["median_step"].round(2)
    profile["mean_step"] = profile["mean_step"].round(2)
    return profile


def analyze(
    csv_path: Path = CSV_PATH,
    anomalies_db: Path = ANOMALIES_DB,
    digest_path: Path = DIGEST_PATH,
) -> dict:
    """Полный проход по логу: anomalies.db + lots_digest.json. Возвращает содержимое digest."""
    df = load_log(Path(csv_path))
    segments: list[dict] = []
    anomaly_rows: list[tuple] = []
    hourly_parts: list[pd.DataFrame] = []

    conn = init_anomalies_db(Path(anomalies_db))
    try:
        for series, g in df.groupby("series"):
            processed, series_segments, series_anomalies = process_series(series, g)
            segments.extend(series_segments)
            anomaly_rows.extend(series_anomalies)
            hourly_parts.append(hourly_rows(processed))

        conn.executemany(
            """
            INSERT OR IGNORE INTO anomalies (
                ts_khv, series, weekday, hour_khv, kind,
                dt_min, prev_lots, total_lots, raw_delta, delta_pct, threshold
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            anomaly_rows,
        )
        conn.commit()
    finally:
        conn.close()

    profile = build_weekday_hour_profile(hourly_parts)
    digest = {
        "timezone": TZ,
        "segments": segments,
        "by_weekday_hour": profile.to_dict(orient="records"),
        "anomalies_logged": len(anomaly_rows),
    }

    digest_path = Path(digest_path)
    digest_path.parent.mkdir(parents=True, exist_ok=True)
    digest_path.write_text(
        json.dumps(digest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return digest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Разбор лога биржи t2: аномалии, участки снижения и профиль по (день недели, час)."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=CSV_PATH,
        help="входной лог снимков (по умолчанию %(default)s)",
    )
    parser.add_argument(
        "--anomalies-db",
        type=Path,
        default=ANOMALIES_DB,
        help="SQLite-база для аномалий (по умолчанию %(default)s)",
    )
    parser.add_argument(
        "--digest",
        type=Path,
        default=DIGEST_PATH,
        help="JSON-сводка (по умолчанию %(default)s)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    digest = analyze(args.csv, args.anomalies_db, args.digest)
    print(
        f"Участков снижения: {len(digest['segments'])} | "
        f"Записей в anomalies.db: {digest['anomalies_logged']} | "
        f"Строк профиля (день, час): {len(digest['by_weekday_hour'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
