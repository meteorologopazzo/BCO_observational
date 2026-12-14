#%%

from datetime import datetime, timedelta
import intake
import pandas as pd

import matplotlib.pyplot as plt

cat = intake.open_catalog("https://tcodata.mpimet.mpg.de/catalog.yaml")

#%% 
# --- SURFACE WEATHER STATION
wxt = cat.BCO.surfacemet.to_dask()  #.surfacemet_wxt_v1.to_dask()
wxt = wxt #.sel(time=slice('2015-01-01','2024-12-31'))  #sel(time=slice(datetime(year=2020, month=2, day=1, hour=0, minute=0), datetime(year=2020, month=3, day=1, hour=0, minute=0)) ) #slice(datetime.now() - timedelta(days=5), datetime.now())) #.plot(figsize=(12, 4));

# --- things I will need later
cp = 1004   # J / Kg K
Lv = 2.5e6  # J / Kg
grav  = 9.81   # m / s^2


eurec4a_time = slice("2020-01-10", "2020-02-20")
orcestra_time = slice("2024-09-07", "2024-09-28")

#%%
fig, ax = plt.subplots(2, 2, figsize=(12, 4), constrained_layout=True)

rr = wxt.rain_intensity.sel(time=eurec4a_time)
rr.plot(ax=ax[0,0])
mm_per_10s = (rr / 3600) * 10
(mm_per_10s).cumsum(dim="time").plot(ax=ax[0,1])


#######

rr = wxt.rain_intensity.sel(time=orcestra_time)
rr.plot(ax=ax[1,0])

mm_per_10s = (rr / 3600) * 10
(mm_per_10s).cumsum(dim="time").plot(ax=ax[1,1])


for x in [ax[0,1], ax[1,1]]:
    x.set_ylabel("Cumulative Rainfall / mm")

for x in [ax[0,0], ax[1,0]]:
    x.set_ylabel(r"Rainfall rate / $\rm mm ~ h^{-1}$")

#%%
def get_rain_events(wxt, time_sel, threshold=0.1):
    rr = wxt.rain_intensity.sel(time=time_sel)

    if rr.chunks is not None:
        rr = rr.compute()

    mask_rainy = rr > threshold
    group_id = (mask_rainy != mask_rainy.shift(time=1)).cumsum("time")

    cleanSeries = []
    for _, group in mask_rainy.groupby(group_id.rename("group_id")):
        if bool(group.isel(time=0)):                  # True segment
            start = group["time"].isel(time=0).values
            end   = group["time"].isel(time=-1).values
            duration = end - start
            duration_hr = pd.Timedelta(duration) / pd.Timedelta(hours=1)

            prec = group.sum(dim="time")
            prec = prec * (10 / 3600)  # mm per 10s

            cleanSeries.append({"start": start,\
                                   "end": end, \
                                   "duration_hr": duration_hr, \
                                   "precipitation_mm": float(prec.values)
                                   }
                                       )

    return pd.DataFrame(cleanSeries)


rainy_events_eurec4a = get_rain_events(wxt, eurec4a_time)
rainy_events_orcestra = get_rain_events(wxt, orcestra_time)

#%%

print(f"total number of events from EU = {len(rainy_events_eurec4a)}")
print(f"total number of events from OR = {len(rainy_events_orcestra)}")


#%%
fig, ax = plt.subplots(1,2)
ax[0].hist((rainy_events_eurec4a.duration_hr)*60, bins=20, histtype="step", alpha=0.5, color="orange", label="EUREC4A")
ax[0].hist((rainy_events_orcestra.duration_hr)*60, bins=20, histtype="step", alpha=0.5, color="blue", label="ORCESTRA")

ax[0].set_title("Distribution of rain events duration")
ax[0].set_xlabel("Duration / min")
ax[0].set_ylabel("Abs. frequency")
ax[0].legend()

ax[1].hist((rainy_events_eurec4a.precipitation_mm), bins=20, histtype="step", alpha=0.5, color="orange", label="EUREC4A")
ax[1].hist((rainy_events_orcestra.precipitation_mm), bins=20, histtype="step", alpha=0.5, color="blue", label="ORCESTRA")

ax[1].set_title("Distribution of rain events precipitation")
ax[1].set_xlabel("Precipitation / mm")
ax[1].set_ylabel("Abs. frequency")
ax[1].legend()

for x in ax:
    for spine in ["right", "top"]:
        x.spines[spine].set_visible(False)

#%%
