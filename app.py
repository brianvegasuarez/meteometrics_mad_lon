import pandas as pd
import requests

URL_MADRID = "https://meteometrics.rlopez.org/clean-historical-data/MAD"
URL_LONDON = "https://meteometrics.rlopez.org/clean-historical-data/LON"


def load_data() -> pd.DataFrame:
    response_madrid = requests.get(URL_MADRID, timeout=30)
    response_madrid.raise_for_status()
    data_madrid = response_madrid.json()

    response_london = requests.get(URL_LONDON, timeout=30)
    response_london.raise_for_status()
    data_london = response_london.json()

    df_madrid = pd.json_normalize(data_madrid)
    df_madrid["city"] = "Madrid"

    df_london = pd.json_normalize(data_london)
    df_london["city"] = "Londres"

    df_total = pd.concat([df_madrid, df_london], ignore_index=True, sort=False)

    temperature_is_fahrenheit = df_total["metrics.temperature.unit"].eq("F")
    # La fórmula vectorizada convierte F a C y solo afecta las filas marcadas.
    for column in (
        "metrics.temperature.max",
        "metrics.temperature.avg",
        "metrics.temperature.min",
    ):
        df_total.loc[temperature_is_fahrenheit, column] = (
            df_total.loc[temperature_is_fahrenheit, column] - 32
        ) * 5 / 9
    df_total.loc[temperature_is_fahrenheit, "metrics.temperature.unit"] = "C"

    precipitation_is_inches = df_total["metrics.precipitation.unit"].eq("inches")
    # Una pulgada equivale a 25.4 mm; las demás filas conservan su valor original.
    df_total.loc[precipitation_is_inches, "metrics.precipitation.avg"] = (
        df_total.loc[precipitation_is_inches, "metrics.precipitation.avg"] * 25.4
    )
    df_total.loc[precipitation_is_inches, "metrics.precipitation.unit"] = "mm"

    df_total = df_total.sort_values(["city", "year", "month"]).reset_index(drop=True)
    df_total["thermal_range"] = (
        df_total["metrics.temperature.max"] - df_total["metrics.temperature.min"]
    )
    df_total["cumulative_rain_year"] = df_total.groupby(["city", "year"])[
        "metrics.precipitation.avg"
    ].cumsum()

    rain_for_kpi = df_total["metrics.precipitation.avg"].where(
        df_total["metrics.precipitation.avg"] != 0
    )
    # El índice no está definido cuando la lluvia media del mes es cero.
    df_total["kpi.heat_stress_index"] = (
        df_total["metrics.temperature.max"] / rain_for_kpi
    )

    monthly_average_temperature = df_total["metrics.temperature.avg"]
    city_temperature_mean = df_total.groupby("city")[
        "metrics.temperature.avg"
    ].transform("mean")
    city_temperature_std = df_total.groupby("city")[
        "metrics.temperature.avg"
    ].transform("std")
    df_total["kpi.temp_zscore"] = (
        (monthly_average_temperature - city_temperature_mean)
        / city_temperature_std.where(city_temperature_std != 0)
    )
    return df_total


if __name__ == "__main__":
    try:
        df_total = load_data()
        print(f"DataFrame enriquecido: {len(df_total)} registros")
        print(df_total.head())
    except requests.exceptions.RequestException as error:
        print(f"Error en la petición: {error}")
