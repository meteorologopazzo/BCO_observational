#%%

from datetime import datetime, timedelta
import intake
import pandas as pd

import matplotlib.pyplot as plt
import numpy as np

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
    if time_sel is None:
        rr = wxt.rain_intensity
    else:
        rr = wxt.rain_intensity.sel(time=time_sel)

    if rr.chunks is not None:
        rr = rr.compute()

    mask_rainy = rr > threshold
    group_id = (mask_rainy != mask_rainy.shift(time=1)).cumsum("time")

    cleanSeries = []
    for _, mask_g in mask_rainy.groupby(group_id.rename("group_id")):
        if bool(mask_g.isel(time=0)):                  # True segment
            rr_g = rr.sel(time=mask_g.time)
            start = mask_g["time"].isel(time=0).values
            end   = mask_g["time"].isel(time=-1).values
            duration = end - start
            duration_hr = pd.Timedelta(duration) / pd.Timedelta(hours=1)

            cleanSeries.append({"start": start,\
                                   "end": end, \
                                   "duration_hr": duration_hr, \
                                   "precipitation_mm": float((rr_g * 10 / 3600).sum("time")),
                                   }
                                       )

    return pd.DataFrame(cleanSeries)

#%%

rainy_events_eurec4a = get_rain_events(wxt, eurec4a_time)
rainy_events_orcestra = get_rain_events(wxt, orcestra_time)
print(f"total number of events from EU = {len(rainy_events_eurec4a)}")
print(f"total number of events from OR = {len(rainy_events_orcestra)}")

t = wxt.sel(time=eurec4a_time).time.values
print(f"average events per day EU = {len(rainy_events_eurec4a) / ((t[-1] - t[0]) / np.timedelta64(1, 'D'))}")

t = wxt.sel(time=orcestra_time).time.values
print(f"average events per day OR = {len(rainy_events_orcestra) / ((t[-1] - t[0]) / np.timedelta64(1, 'D'))}")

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

# compare with climatology
def rainy_events_per_month(wxt, months):
    '''
    input:
        -wxt: wxt from catalog
        -months: list of integers
    output:
        - datatframe with monthly statistics
    '''
    ds = wxt.sel(time=wxt.time.dt.month.isin(months))
    ym = ds.time.dt.strftime("%Y-%m")
    # ds = ds.resample(time="1ME")
    

    all_events = {}

    for key, ds_m in ds.groupby(ym):
        rain_ev = get_rain_events(ds_m, time_sel=None)
        all_events[key] = {"nan_points":ds_m.rain_intensity.isnull().sum().values,
                           "nan_days":ds_m.rain_intensity.isnull().sum().values / (24*3600/10),
                           "rain_events":rain_ev,
                           "total_events":len(rain_ev),
                           "events_per_day":len(rain_ev) / ((ds_m.time.values[-1] - ds_m.time.values[0]) / np.timedelta64(1, 'D')),
                           "total_precipitation":rain_ev.precipitation_mm.sum()}

    return pd.DataFrame(all_events).T


#%%
df_rain_jf = rainy_events_per_month(wxt, [1,2])
df_rain_as = rainy_events_per_month(wxt, [8,9])

# %%
fig, ax = plt.subplots(1,1)
ax_t = ax.twiny()
df_rain_jf.events_per_day.plot(ax=ax, color="orange")
df_rain_as.events_per_day.plot(ax=ax_t, color="blue")

ax.set_title("Rainy events (> 0.1 mm/h) per day")


fig, ax = plt.subplots(1,1)
ax_t = ax.twiny()
df_rain_jf.total_precipitation.plot(ax=ax, color="orange")
df_rain_as.total_precipitation.plot(ax=ax_t, color="blue")

ax.set_title("Total Precipitation per month / mm")






#%%
df_rain_jfas = rainy_events_per_month(wxt, [1,2,8,9])

#%%
import calendar 


#############  total_precipitation  ##############

tp = df_rain_jfas["total_precipitation"].astype(float)
idx = pd.PeriodIndex(tp.index, freq="M")

pivot = (
    tp.set_axis(idx)
      .to_frame("tp")
      .assign(year=idx.year, month=idx.month)
      .pivot(index="year", columns="month", values="tp")
)
pivot.columns = [calendar.month_abbr[m] for m in pivot.columns]

fig, ax = plt.subplots(figsize=(8, 4))
pivot.plot.bar(ax=ax, rot=0, width=0.8)
ax.set_xlabel("Year")
ax.set_ylabel("Total precipitation / mm")
ax.legend(title="Month")
ax.grid(axis="y", alpha=0.3)



#############  total_events  ##############

tp = df_rain_jfas["total_events"].astype(float)
idx = pd.PeriodIndex(tp.index, freq="M")

pivot = (
    tp.set_axis(idx)
      .to_frame("tp")
      .assign(year=idx.year, month=idx.month)
      .pivot(index="year", columns="month", values="tp")
)
pivot.columns = [calendar.month_abbr[m] for m in pivot.columns]

fig, ax = plt.subplots(figsize=(8, 4))
pivot.plot.bar(ax=ax, rot=0, width=0.8)
ax.set_xlabel("Year")
ax.set_ylabel("total events")
ax.legend(title="Month")
ax.grid(axis="y", alpha=0.3)



############  events_per_day  ###############

tp = df_rain_jfas["events_per_day"].astype(float)
idx = pd.PeriodIndex(tp.index, freq="M")

pivot = (
    tp.set_axis(idx)
      .to_frame("tp")
      .assign(year=idx.year, month=idx.month)
      .pivot(index="year", columns="month", values="tp")
)
pivot.columns = [calendar.month_abbr[m] for m in pivot.columns]

fig, ax = plt.subplots(figsize=(8, 4))
pivot.plot.bar(ax=ax, rot=0, width=0.8)
ax.set_xlabel("Year")
ax.set_ylabel("# events / day")
ax.legend(title="Month")
ax.grid(axis="y", alpha=0.3)

