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
def get_rain_events(wxt, time_sel, min_intensity=0.1, min_duration=1/60):
    '''
    input:
    - wxt from catalog
    - time_sel = slice obj, time window
    - min_intensity = minimum rain rate (mm/hr)
    - min_duration = minimum duration (hr)

    output:
    - pandas dataframe with start, end, duration and cumulated precipitation of the event
    '''

    if time_sel is None:
        rr = wxt.rain_intensity
    else:
        rr = wxt.rain_intensity.sel(time=time_sel)

    if rr.chunks is not None:
        rr = rr.compute()

    mask_rainy = rr > min_intensity
    group_id = (mask_rainy != mask_rainy.shift(time=1)).cumsum("time")

    cleanSeries = []
    for _, mask_g in mask_rainy.groupby(group_id.rename("group_id")):
        if bool(mask_g.isel(time=0)):                  # True segment
            rr_g = rr.sel(time=mask_g.time)
            start = mask_g["time"].isel(time=0).values
            end   = mask_g["time"].isel(time=-1).values
            duration = end - start
            duration_hr = pd.Timedelta(duration) / pd.Timedelta(hours=1)

            if duration_hr > min_duration:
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
color_map = {"Jan": "orange", "Feb": "tab:orange", \
             "Aug": "tab:blue", "Sep": "mediumslateblue", }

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
pivot.plot.bar(ax=ax, rot=0, width=0.8, color=color_map)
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
pivot.plot.bar(ax=ax, rot=0, width=0.8, color=color_map)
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
pivot.plot.bar(ax=ax, rot=0, width=0.8, color=color_map)
ax.set_xlabel("Year")
ax.set_ylabel("# events / day")
ax.set_title("mean events per day (> 1 minute, > 0.1 mm/hr)")
ax.legend(title="Month")
ax.grid(axis="y", alpha=0.3)





# %%
# ridgeline plot for duration
from scipy.stats import gaussian_kde


def build_kde_ridgeline_rainDurationMonth(df, var):  # var = duration_hr
    # stack all events, tagged with their month key ("YYYY-MM")
    ev = pd.concat(
        [e.assign(month=k) for k, e in df["rain_events"].items() if len(e)],
        ignore_index=True,
    )

    ev = ev[ev[var] > 0]
    ev["x"] = np.log10(ev[var]*60)  # minutes

    # one density per month (skip months with too few events for a KDE)
    xgrid = np.linspace(ev.x.min(), ev.x.max(), 300)
    dens = {
        m: gaussian_kde(g.x)(xgrid)
        for m, g in ev.groupby("month") if len(g) >= 5
    }

    overlap = 1.8
    ymax = max(d.max() for d in dens.values())
    colors = plt.cm.viridis(np.linspace(0, 1, len(dens)))

    fig, ax = plt.subplots(figsize=(7, 0.6 * len(dens) + 2))
    n = len(dens)
    for i, (m, d) in enumerate(dens.items()):
        base = n - i                         # earliest month at the top
        y = d / ymax * overlap
        ax.fill_between(xgrid, base, base + y, color=colors[i], alpha=0.85, zorder=i)
        ax.plot(xgrid, base + y, color="k", lw=0.8, zorder=i)

    ax.set_yticks(range(n, 0, -1))
    ax.set_yticklabels(dens.keys())
    xt = np.arange(np.floor(xgrid[0]), np.ceil(xgrid[-1]) + 1)
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{10**t:g}" for t in xt])
    ax.set_xlabel("Event duration (min)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()


build_kde_ridgeline_rainDurationMonth(df_rain_jfas, var="duration_hr")

# %%
def kde_rainEvents_duration(df, var, ax, color):
    ev = df.copy()
    ev["x"] = np.log10(ev[var]*60)  # minutes
    xgrid = np.linspace(ev.x.min(), ev.x.max(), 300)
    kde = gaussian_kde(ev.x)
    dens = kde(xgrid)

    ax.plot(xgrid, dens, color=color)
    # ax.set_yticklabels(dens.keys())
    ax.set_ylabel("KDE density")
    xt = np.arange(np.floor(xgrid[0]), np.ceil(xgrid[-1]) + 1)
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{10**t:g}" for t in xt])
    ax.set_xlabel("Event duration / min")
    ax.set_title("KDE distirbutions of rainy events duration in campaigns")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_position(("outward", 10))

fig, ax = plt.subplots(1,1)
kde_rainEvents_duration(rainy_events_eurec4a,  "duration_hr", ax=ax, color="orange")
kde_rainEvents_duration(rainy_events_orcestra, "duration_hr", ax=ax, color="blue")


#%%

## looking at year-wise statistics

def rainy_events_per_year(wxt):
    '''
    input:
        -wxt: wxt from catalog
        -months: list of integers
    output:
        - datatframe with monthly statistics
    '''
    ds = wxt.copy()  #sel(time=wxt.time.dt.month.isin(months))
    ym = ds.time.dt.strftime("%Y")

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

rainy_events_perYear = rainy_events_per_year(wxt)


def build_kde_ridgeline_rainDurationYear(df, var):  # var = duration_hr
    # stack all events, tagged with their month key ("YYYY")
    ev = pd.concat(
        [e.assign(year=k) for k, e in df["rain_events"].items() if len(e)],
        ignore_index=True,
    )

    ev = ev[ev[var] > 0]
    ev["x"] = np.log10(ev[var]*60)  # minutes

    # one density per month (skip months with too few events for a KDE)
    xgrid = np.linspace(ev.x.min(), ev.x.max(), 300)
    dens = {
        m: gaussian_kde(g.x)(xgrid)
        for m, g in ev.groupby("year") if len(g) >= 5
    }

    overlap = 1.8
    ymax = max(d.max() for d in dens.values())
    colors = plt.cm.viridis(np.linspace(0, 1, len(dens)))

    fig, ax = plt.subplots(figsize=(7, 0.6 * len(dens) + 2))
    n = len(dens)
    for i, (m, d) in enumerate(dens.items()):
        base = n - i                         # earliest year at the top
        y = d / ymax * overlap
        ax.fill_between(xgrid, base, base + y, color=colors[i], alpha=0.85, zorder=i)
        ax.plot(xgrid, base + y, color="k", lw=0.8, zorder=i)

    ax.set_yticks(range(n, 0, -1))
    ax.set_yticklabels(dens.keys())
    xt = np.arange(np.floor(xgrid[0]), np.ceil(xgrid[-1]) + 1)
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{10**t:g}" for t in xt])
    ax.set_xlabel("Event duration (min)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()

build_kde_ridgeline_rainDurationYear(rainy_events_perYear, var="duration_hr")

# %%

#########################   OPENING CLOUD MASK DATA   #########################


