"""Тесты plot_daily.py: медианный суточный профиль, сборка HTML и CLI."""

import pandas as pd

import plot_daily as pdl
from test_analyze_lots import make_log

TZ = "Asia/Vladivostok"


def weekday_points() -> list[tuple[pd.Timestamp, dict[str, int]]]:
    """Два понедельника (21.12 и 28.12.2026) и одна пятница, слоты 09:00–09:10."""
    days = [
        (pd.Timestamp("2026-12-21 09:00:00", tz=TZ), (1000, 1010, 1030)),  # Пн: 0, +10, +30
        (pd.Timestamp("2026-12-28 09:00:00", tz=TZ), (5000, 5040, 5060)),  # Пн: 0, +40, +60
        (pd.Timestamp("2026-12-25 09:00:00", tz=TZ), (2000, 1990, 2005)),  # Пт: 0, -10, +5
    ]
    points = []
    for start, lots in days:
        for i, total_lots in enumerate(lots):
            points.append((start + pd.Timedelta(minutes=5 * i), {"sms_100SMS": total_lots}))
    return points


def test_daily_profile_median_across_same_weekday(tmp_path):
    csv_path = make_log(tmp_path / "log.csv", weekday_points())

    profile = pdl.build_daily_profile(pdl.load_log(csv_path))

    assert list(profile["series"].unique()) == ["sms_100SMS"]
    mon = profile[profile["weekday_num"] == 0].set_index("slot_min")["rel_lots"]
    # медиана по двум понедельникам: (10, 40) → 25, (30, 60) → 45
    assert mon.to_dict() == {540: 0.0, 545: 25.0, 550: 45.0}
    fri = profile[profile["weekday_num"] == 4].set_index("slot_min")["rel_lots"]
    assert fri.to_dict() == {540: 0.0, 545: -10.0, 550: 5.0}


def test_build_figure_has_weekday_traces(tmp_path):
    csv_path = make_log(tmp_path / "log.csv", weekday_points())
    profile = pdl.build_daily_profile(pdl.load_log(csv_path))

    fig = pdl.build_figure(profile)

    assert [trace.name for trace in fig.data] == ["Пн", "Пт"]
    assert fig.layout.title.text == (
        "Суточный ход total_lots от 00:00 по Хабаровску (7 дней недели, без фильтрации)"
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
