"""Тесты plot_daily.py: медианный суточный профиль, сборка HTML и CLI."""

import pandas as pd

import plot_daily as pdl
from test_analyze_lots import make_log

TZ = "Asia/Vladivostok"


def weekday_points() -> list[tuple[pd.Timestamp, dict[str, int]]]:
    """Два понедельника (21.12 и 28.12.2026) и одна пятница, слоты 09:00–09:10."""
    days = [
        (pd.Timestamp("2026-12-21 09:00:00", tz=TZ), (1000, 1010, 1030)),
        (pd.Timestamp("2026-12-28 09:00:00", tz=TZ), (5000, 5040, 5060)),
        (pd.Timestamp("2026-12-25 09:00:00", tz=TZ), (2000, 1990, 2005)),
    ]
    points = []
    for start, lots in days:
        for i, total_lots in enumerate(lots):
            points.append((start + pd.Timedelta(minutes=5 * i), {"sms_100SMS": total_lots}))
    return points


def test_daily_profile_median_raw_lots_across_same_weekday(tmp_path):
    csv_path = make_log(tmp_path / "log.csv", weekday_points())

    profile = pdl.build_daily_profile(pdl.load_log(csv_path))

    assert list(profile["series"].unique()) == ["sms_100SMS"]
    # абсолютные total_lots без сдвига к первому замеру суток:
    # медиана по двум понедельникам: (1000, 5000) → 3000, (1010, 5040) → 3025, (1030, 5060) → 3045
    mon = profile[profile["weekday_num"] == 0].set_index("slot_min")["total_lots"]
    assert mon.to_dict() == {540: 3000.0, 545: 3025.0, 550: 3045.0}
    fri = profile[profile["weekday_num"] == 4].set_index("slot_min")["total_lots"]
    assert fri.to_dict() == {540: 2000.0, 545: 1990.0, 550: 2005.0}


def test_build_figure_overlays_days_on_time_of_day(tmp_path):
    csv_path = make_log(tmp_path / "log.csv", weekday_points())
    profile = pdl.build_daily_profile(pdl.load_log(csv_path))

    fig = pdl.build_figure(profile)

    assert [trace.name for trace in fig.data] == ["Пн", "Пт"]
    # ось X — время суток (часы), ось Y — абсолютные total_lots, дни наложены друг на друга
    monday = fig.data[0]
    assert list(monday.x) == [540 / 60, 545 / 60, 550 / 60]
    assert list(monday.y) == [3000.0, 3025.0, 3045.0]
    # никаких фильтров и линий-маркеров (нулевая, вертикаль сгорания) на графике нет
    assert not fig.layout.shapes
    assert fig.layout.title.text == (
        "Суточный ход total_lots по Хабаровску (дни недели наложением, без фильтрации)"
    )


def test_render_writes_html(tmp_path):
    csv_path = make_log(tmp_path / "log.csv", weekday_points())
    out_html = tmp_path / "out" / "daily_trends.html"

    summary = pdl.render(csv_path, out_html)

    assert summary["series"] == ["sms_100SMS"]
    assert summary["profile_points"] == 6  # 3 слота × 2 дня недели (Пн и Пт)
    # кириллица в JSON plotly экранируется как \uXXXX, поэтому проверяем ASCII-маркеры
    html = out_html.read_text(encoding="utf-8")
    assert "Plotly.newPlot" in html
    assert "sms_100SMS" in html  # заголовок подграфа


def test_main_cli_uses_custom_paths(tmp_path, capsys):
    csv_path = make_log(tmp_path / "log.csv", weekday_points())
    out_html = tmp_path / "daily_trends.html"

    assert pdl.main(["--csv", str(csv_path), "--out", str(out_html)]) == 0
    assert out_html.exists()
    assert "Сохранено" in capsys.readouterr().out
