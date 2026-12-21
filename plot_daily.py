"""Визуализация лога биржи t2: суточный ход лотов по дням недели.

Отдельный от analyze_lots.py скрипт. Читает тот же t2_market_log.csv (через
analyze_lots.load_log — единый парсинг поясов и сборка серий) и для каждой
серии рисует абсолютные total_lots против времени суток: дни накладываются
друг на друга (08:00 любого дня — в одной точке оси X и на одной высоте).
На каждом 5-минутном слоте берётся медиана по одноимённым дням недели.

Никаких сдвигов, фильтров и обработки разрывов: ряд рисуется как есть,
поэтому сгорание лотов в 07:00 видно обычной ступенькой вниз.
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
    """Медиана total_lots по (серия, день недели, слот 5 мин): дни накладываются по времени суток."""
    df = df.copy()
    df["weekday_num"] = df["ts"].dt.day_of_week
    # Округляем время до шага 5 минут, чтобы дни ровно ложились друг на друга
    df["slot_min"] = (df["ts"].dt.hour * 60 + df["ts"].dt.minute) // SLOT_MIN * SLOT_MIN

    # Абсолютные total_lots без сдвигов и фильтров: одно и то же время суток
    # у разных дней оказывается в одной точке оси X и на одной высоте
    return df.groupby(["series", "weekday_num", "slot_min"], as_index=False)["total_lots"].median()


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
                    y=day_df["total_lots"],
                    mode="lines",
                    name=wd_name,
                    legendgroup=wd_name,
                    showlegend=(idx == 0),
                    line={"color": color, "width": 2},
                    hovertemplate=(
                        f"{wd_name} | %{{x:.2f}} ч | "
                        "total_lots: %{y:.0f}<extra></extra>"
                    ),
                ),
                row=r,
                col=c,
            )

    fig.update_xaxes(
        range=[0, 24],
        tickvals=list(range(0, 25, 2)),
        ticktext=[f"{h:02d}:00" for h in range(0, 25, 2)],
    )
    fig.update_yaxes(title_text="total_lots")
    fig.update_layout(
        title="Суточный ход total_lots по Хабаровску (дни недели наложением, без фильтрации)",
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
