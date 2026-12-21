"""Визуализация лога биржи t2: суточный ход лотов по дням недели.

Отдельный от analyze_lots.py скрипт. Читает тот же t2_market_log.csv (через
analyze_lots.load_log — единый парсинг поясов и сборка серий) и для каждой
серии рисует медианное отклонение total_lots от первого замера суток на
каждом 5-минутном слоте. Дни недели — разные цвета, 7:00 по Хабаровску
(00:00 МСК) — штатное сгорание лотов, помечено вертикальной линией.

Ряд не фильтруется: сгорание и выбросы остаются на графике как есть.
Результат — один самодостаточный HTML с plotly (JS подгружается с CDN).
"""

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analyze_lots import BASE_DIR, CSV_PATH, load_log

DAILY_HTML = BASE_DIR / "daily_trends.html"

SLOT_MIN = 5       # сетка времени, чтобы дни ровно ложились друг на друга, минут
RESET_HOUR = 7.0   # 00:00 МСК = 07:00 Хабаровск — штатное сгорание лотов

WEEKDAYS = [
    (0, "Пн", "#1f77b4"),
    (1, "Вт", "#ff7f0e"),
    (2, "Ср", "#2ca02c"),
    (3, "Чт", "#d62728"),
    (4, "Пт", "#9467bd"),
    (5, "Сб", "#8c564b"),
    (6, "Вс", "#e377c2"),
]


def build_daily_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Медианное отклонение total_lots от первого замера суток по (серия, день недели, слот)."""
    df = df.copy()
    df["date_khv"] = df["ts"].dt.date
    df["weekday_num"] = df["ts"].dt.day_of_week
    # Округляем время до шага 5 минут, чтобы дни ровно ложились друг на друга
    df["slot_min"] = (df["ts"].dt.hour * 60 + df["ts"].dt.minute) // SLOT_MIN * SLOT_MIN

    # Отклонение от первого замера суток (00:00 по Хабаровску), без фильтрации
    first_of_day = df.groupby(["series", "date_khv"])["total_lots"].transform("first")
    df["rel_lots"] = df["total_lots"] - first_of_day

    # Медиана по всем одноимённым дням недели на каждом 5-минутном слоте
    return df.groupby(["series", "weekday_num", "slot_min"], as_index=False)["rel_lots"].median()


def build_figure(profile: pd.DataFrame) -> go.Figure:
    """Собирает HTML-фигуру: по подграфу на серию, в каждом — 7 линий дней недели."""
    series_list = sorted(profile["series"].unique())
    cols = 2
    rows = (len(series_list) + cols - 1) // cols

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=series_list,
        shared_xaxes=True,
        vertical_spacing=0.08,
        horizontal_spacing=0.06,
    )

    for idx, series in enumerate(series_list):
        r = idx // cols + 1
        c = idx % cols + 1
        sub = profile[profile["series"] == series]

        for wd_num, wd_name, color in WEEKDAYS:
            day_df = sub[sub["weekday_num"] == wd_num].sort_values("slot_min")
            if day_df.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=day_df["slot_min"] / 60.0,
                    y=day_df["rel_lots"],
                    mode="lines",
                    name=wd_name,
                    legendgroup=wd_name,
                    showlegend=(idx == 0),
                    line={"color": color, "width": 2},
                    hovertemplate=(
                        f"{wd_name} | %{{x:.2f}} ч | "
                        "Δ от старта дня: %{y:+.0f}<extra></extra>"
                    ),
                ),
                row=r,
                col=c,
            )

        fig.add_hline(y=0, line_dash="dot", line_color="gray", row=r, col=c)
        fig.add_vline(x=RESET_HOUR, line_dash="dash", line_color="crimson", opacity=0.45, row=r, col=c)

    fig.update_xaxes(
        range=[0, 24],
        tickvals=list(range(0, 25, 2)),
        ticktext=[f"{h:02d}:00" for h in range(0, 25, 2)],
    )
    fig.update_yaxes(title_text="Δ лотов")
    fig.update_layout(
        title="Суточный ход total_lots от 00:00 по Хабаровску (7 дней недели, без фильтрации)",
        height=320 * rows,
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def render(csv_path: Path = CSV_PATH, out_html: Path = DAILY_HTML) -> dict:
    """Строит daily_trends.html по логу. Возвращает сводку по построенному профилю."""
    df = load_log(Path(csv_path))
    profile = build_daily_profile(df)
    fig = build_figure(profile)

    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_html, include_plotlyjs="cdn")

    return {
        "html": str(out_html),
        "series": sorted(profile["series"].unique().tolist()),
        "profile_points": int(len(profile)),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Визуализация: суточный ход total_lots по дням недели (медианный профиль) в HTML."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=CSV_PATH,
        help="входной лог снимков (по умолчанию %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DAILY_HTML,
        help="HTML-файл с графиками (по умолчанию %(default)s)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = render(args.csv, args.out)
    print(
        f"Сохранено: {summary['html']} | серий: {len(summary['series'])} | "
        f"точек профиля: {summary['profile_points']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
