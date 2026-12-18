import calendar
import os
import cdsapi

client = cdsapi.Client()

dataset = "derived-era5-pressure-levels-daily-statistics"
out_dir = r"f:\CAT_MODELING\Mumbai_recreated flood susceptibility map\data\era5"
os.makedirs(out_dir, exist_ok=True)

for year in range(2001, 2026):
    for month in [5, 6, 7, 8, 9]:
        target = os.path.join(
            out_dir, f"era5_pl_850hpa_daily_mean_{year}_{month:02d}.zip"
        )
        if os.path.exists(target):
            print(f"Skipping {year}-{month:02d} (already exists)")
            continue

        num_days = calendar.monthrange(year, month)[1]
        days = [f"{d:02d}" for d in range(1, num_days + 1)]

        request = {
            "product_type": "reanalysis",
            "variable": [
                "u_component_of_wind",
                "v_component_of_wind",
                "specific_humidity",
            ],
            "pressure_level": ["850"],
            "year": [str(year)],
            "month": [f"{month:02d}"],
            "day": days,
            "daily_statistic": "daily_mean",
            "time_zone": "utc+00:00",
            "frequency": "1_hourly",
            "area": [21, 72, 17.25, 75.75],  # [North, West, South, East]
            "format": "netcdf",
        }

        print(f"Downloading {target}...")
        client.retrieve(dataset, request, target)
        print(f"Saved {target}")
