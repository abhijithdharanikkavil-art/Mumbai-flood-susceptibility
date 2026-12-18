import os
import glob
import xarray as xr

in_dir = r"f:\CAT_MODELING\Mumbai_recreated flood susceptibility map\data\era5\edh_yearly"
out_file = r"f:\CAT_MODELING\Mumbai_recreated flood susceptibility map\data\era5\era5_pl_850hpa_daily_mean_2001_2025.nc"

files = sorted(glob.glob(os.path.join(in_dir, "era5_pl_850hpa_daily_*.nc")))
print(f"Found {len(files)} files")

ds = xr.open_mfdataset(files, combine="by_coords").load()

# Sort along time just to be safe
time_dim = "valid_time" if "valid_time" in ds.dims else "time"
ds = ds.sortby(time_dim)

ds.to_netcdf(out_file)
ds.close()

print(f"Saved single NetCDF file to:\n  {out_file}")
print(ds)
