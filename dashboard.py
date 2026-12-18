import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

from app import load_data


CITY_COLORS = {"Madrid": "#d62728", "Londres": "#1f77b4"}
MONTH_NAMES_ES = [
    "Enero",
    "Febrero",
    "Marzo",
    "Abril",
    "Mayo",
    "Junio",
    "Julio",
    "Agosto",
    "Septiembre",
    "Octubre",
    "Noviembre",
    "Diciembre",
]


@st.cache_data(ttl=3600, show_spinner="Cargando y normalizando los datos...")
def get_dashboard_data() -> pd.DataFrame:
    df = load_data().copy()
    df["date"] = pd.to_datetime(
        {"year": df["year"], "month": df["month"], "day": 1}
    )
    return df


def build_evolution_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    for city, color in CITY_COLORS.items():
        city_data = df[df["city"] == city].sort_values("date")
        fig.add_trace(
            go.Scatter(
                x=city_data["date"],
                y=city_data["metrics.temperature.min"],
                mode="lines",
                line={"color": color, "width": 1},
                name=f"{city} mínima",
                legendgroup=city,
                showlegend=False,
                hovertemplate="%{x|%b %Y}<br>Mínima: %{y:.1f} °C<extra>"
                + city
                + "</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=city_data["date"],
                y=city_data["metrics.temperature.max"],
                mode="lines",
                line={"color": color, "width": 1},
                fill="tonexty",
                fillcolor=(
                    "rgba(214, 39, 40, 0.16)"
                    if city == "Madrid"
                    else "rgba(31, 119, 180, 0.16)"
                ),
                name=f"{city} rango mín.–máx.",
                legendgroup=city,
                hovertemplate="%{x|%b %Y}<br>Máxima: %{y:.1f} °C<extra>"
                + city
                + "</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=city_data["date"],
                y=city_data["metrics.temperature.avg"],
                mode="lines",
                line={"color": color, "width": 2.5},
                name=f"{city} media",
                legendgroup=city,
                hovertemplate="%{x|%b %Y}<br>Media: %{y:.1f} °C<extra>"
                + city
                + "</extra>",
            )
        )

    fig.update_layout(
        title="Evolución mensual de la temperatura",
        xaxis_title="Fecha",
        yaxis_title="Temperatura (°C)",
        hovermode="x unified",
        legend_title="Ciudad y medida",
        template="plotly_white",
    )
    return fig


def build_climate_radar(df: pd.DataFrame) -> go.Figure:
    monthly_profile = (
        df.groupby(["city", "month"], as_index=False)
        .agg(
            temperature_avg=("metrics.temperature.avg", "mean"),
            precipitation_avg=("metrics.precipitation.avg", "mean"),
        )
        .sort_values("month")
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "polar"}, {"type": "polar"}]],
        subplot_titles=("Temperatura media (°C)", "Precipitación media (mm)"),
    )

    for city, color in CITY_COLORS.items():
        city_profile = monthly_profile[monthly_profile["city"] == city].set_index(
            "month"
        )
        temperatures = [
            city_profile["temperature_avg"].get(month, None)
            for month in range(1, 13)
        ]
        precipitation = [
            city_profile["precipitation_avg"].get(month, None)
            for month in range(1, 13)
        ]
        fig.add_trace(
            go.Scatterpolar(
                r=temperatures + [temperatures[0]],
                theta=MONTH_NAMES_ES + [MONTH_NAMES_ES[0]],
                name=city,
                legendgroup=city,
                showlegend=True,
                fill="toself",
                line={"color": color},
                opacity=0.75,
                hovertemplate="%{theta}<br>%{r:.1f} °C<extra>" + city + "</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatterpolar(
                r=precipitation + [precipitation[0]],
                theta=MONTH_NAMES_ES + [MONTH_NAMES_ES[0]],
                name=city,
                legendgroup=city,
                showlegend=False,
                fill="toself",
                line={"color": color},
                opacity=0.75,
                hovertemplate="%{theta}<br>%{r:.1f} mm<extra>" + city + "</extra>",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        title="Perfil climático mensual medio (histórico)",
        template="plotly_white",
        height=650,
        legend_title="Ciudad",
        polar={"angularaxis": {"categoryorder": "array", "categoryarray": MONTH_NAMES_ES}},
        polar2={
            "angularaxis": {
                "categoryorder": "array",
                "categoryarray": MONTH_NAMES_ES,
            }
        },
    )
    return fig


def describe_evolution(df: pd.DataFrame) -> str:
    first_year = int(df["year"].min())
    last_year = int(df["year"].max())
    first_year_months = set(df.loc[df["year"] == first_year, "month"])
    last_year_months = set(df.loc[df["year"] == last_year, "month"])
    comparable_months = sorted(first_year_months & last_year_months)
    comparison_data = df[
        df["year"].isin([first_year, last_year])
        & df["month"].isin(comparable_months)
    ]
    annual_temperature = (
        comparison_data.groupby(["city", "year"])["metrics.temperature.avg"]
        .mean()
        .reset_index()
    )
    ranges = df.groupby("city")["thermal_range"].mean()
    widest_range_city = ranges.idxmax()
    compared_month_names = ", ".join(
        MONTH_NAMES_ES[month - 1] for month in comparable_months
    )
    interpretations = []

    for city in CITY_COLORS:
        city_years = annual_temperature[annual_temperature["city"] == city].sort_values(
            "year"
        )
        first = city_years.iloc[0]
        last = city_years.iloc[-1]
        difference = last["metrics.temperature.avg"] - first["metrics.temperature.avg"]
        trend = (
            "subió"
            if difference > 0
            else "bajó"
            if difference < 0
            else "se mantuvo"
        )
        interpretations.append(
            f"{city}: la temperatura media de esos meses {trend} "
            f"{abs(difference):.1f} °C entre {int(first['year'])} "
            f"y {int(last['year'])}."
        )

    return (
        "La línea muestra la temperatura media mensual y la banda sombreada el "
        "intervalo entre la mínima y la máxima. La comparación entre el primer y "
        f"último año usa los mismos meses disponibles ({compared_month_names}). "
        + " ".join(interpretations)
        + f" La mayor amplitud térmica mensual media del periodo corresponde a "
        f"{widest_range_city} ({ranges[widest_range_city]:.1f} °C)."
    )


def describe_climate_profile(df: pd.DataFrame) -> str:
    monthly_profile = (
        df.groupby(["city", "month"], as_index=False)
        .agg(
            temperature_avg=("metrics.temperature.avg", "mean"),
            precipitation_avg=("metrics.precipitation.avg", "mean"),
        )
    )
    insights = []
    for city in CITY_COLORS:
        city_profile = monthly_profile[monthly_profile["city"] == city]
        warmest = city_profile.loc[city_profile["temperature_avg"].idxmax()]
        wettest = city_profile.loc[city_profile["precipitation_avg"].idxmax()]
        insights.append(
            f"{city}: mes más cálido, {MONTH_NAMES_ES[int(warmest['month']) - 1]} "
            f"({warmest['temperature_avg']:.1f} °C); mes más lluvioso, "
            f"{MONTH_NAMES_ES[int(wettest['month']) - 1]} "
            f"({wettest['precipitation_avg']:.1f} mm)."
        )
    return (
        "Cada radar resume el promedio histórico por mes. Las escalas radiales son "
        "independientes porque temperatura y precipitación tienen unidades distintas. "
        + " ".join(insights)
    )


def main() -> None:
    st.set_page_config(page_title="Clima: Madrid y Londres", layout="wide")
    st.title("Comparativa climática: Madrid y Londres")
    st.write(
        "Datos históricos normalizados a °C y mm. Las ciudades mantienen el mismo "
        "color en todas las visualizaciones."
    )

    try:
        df = get_dashboard_data()
    except requests.exceptions.RequestException as error:
        st.error(f"No se pudieron cargar los datos meteorológicos: {error}")
        st.stop()

    st.header("Resumen instantáneo")
    latest = (
        df.sort_values("date")
        .groupby("city", sort=False)
        .tail(1)
        .set_index("city")
    )
    summary_columns = st.columns(2)
    for column, (city, marker) in zip(summary_columns, (("Madrid", "🔴"), ("Londres", "🔵"))):
        if city not in latest.index:
            continue
        record = latest.loc[city]
        with column:
            st.subheader(f"{marker} {city}")
            st.caption(
                f"Último registro: {MONTH_NAMES_ES[int(record['month']) - 1]} "
                f"{int(record['year'])}"
            )
            metrics = st.columns(2)
            metrics[0].metric("Temperatura media", f"{record['metrics.temperature.avg']:.1f} °C")
            metrics[1].metric("Temperatura máxima", f"{record['metrics.temperature.max']:.1f} °C")
            metrics[0].metric("Precipitación media", f"{record['metrics.precipitation.avg']:.1f} mm")
            metrics[1].metric("Índice UV máximo", f"{record['metrics.uv_index_max']:.1f}")

    st.header("Evolución de temperaturas")
    st.plotly_chart(build_evolution_chart(df), width="stretch")
    st.markdown(f"**Interpretación:** {describe_evolution(df)}")

    st.header("Perfil climático mensual")
    st.plotly_chart(build_climate_radar(df), width="stretch")
    st.markdown(f"**Interpretación:** {describe_climate_profile(df)}")


if __name__ == "__main__":
    main()
