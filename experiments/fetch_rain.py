"""Sec. 6.4: download hourly precipitation-probability forecasts (GFS, ECMWF, ICON ensembles, Open-Meteo Historical
Forecast API) and ERA5 hourly precipitation for the 30 cities, 2024-05-01 -> 2026-10-31.  Keeps the hour
ending at HOUR local time.  The Historical Forecast API stitches together the first hours of successive runs,
so lead times are short.  Output: data/rain.csv.  Runtime: a few minutes (one request per city and API).
"""
import json
import time
import urllib.parse
import urllib.request
import pandas as pd
from fetch_data import CITIES, get_json, DATA

START, END, HOUR = "2024-05-01", "2026-10-31", 12
MODELS = ["gfs_seamless", "ecmwf_ifs025", "icon_seamless"]

if __name__ == "__main__":
    out = DATA / "rain.csv"
    frames = []
    for name, lat, lon, _ in CITIES:
        print("rain", name, flush=True)
        q = dict(latitude=lat, longitude=lon, start_date=START, end_date=END, hourly="precipitation_probability",
                 models=",".join(MODELS), timezone="Europe/Paris")
        f = pd.DataFrame(get_json("https://historical-forecast-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q))["hourly"])
        q = dict(latitude=lat, longitude=lon, start_date=START, end_date=END, hourly="precipitation", models="era5",
                 timezone="Europe/Paris")
        e = pd.DataFrame(get_json("https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q))["hourly"])
        d = f.merge(e, on="time")
        d = d[pd.to_datetime(d.time).dt.hour == HOUR].copy()
        d.columns = [c.replace("precipitation_probability_", "p_").replace("_seamless", "").replace("_ifs025", "") for c in d.columns]
        d.insert(0, "city", name)
        frames.append(d)
        time.sleep(1.0)
    pd.concat(frames).to_csv(out, index=False)
    print("done")
