# Assignment 5 — EDA of a Public Bike-Sharing Dataset with 5 Verified Insights

**Dataset:** UCI Machine Learning Repository, *Bike Sharing Dataset* (day.csv), as published at
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset — based on Capital Bikeshare data from
Washington, D.C., 2011-2012. Credit: Fanaee-T, H. (2013), licence CC BY 4.0.
**AI check:** an AI assistant was used for the AI check in Section 4 only. Everything else was
written and run here.

## Summary

731 days, no missing values, no duplicate rows. Daily rentals average 4,504 rides (median 4,548,
SD 1,937) and are close to symmetric. Season and weather are the strongest patterns in the data:
median Summer rentals are 5,354 against 2,209 in Winter, and the 21 rain-or-snow days run at a
median of 1,817. Warmer days go with more rentals (r = 0.63), but inside Summer that link almost
disappears (r = -0.03), which says the seasonal pattern, not temperature alone, is what moves the
numbers. Every finding below is EXPLORATORY and no finding claims a cause.

## 1. Business question and plan

**The manager's words:** "Rentals go up and down and I do not know why. Help me plan bike
rebalancing and maintenance for the next quarter."

**The decision this supports:** how to split the next quarter's rebalancing effort and maintenance
downtime between seasons, and which kinds of days to staff up for. It is a planning question, not
a forecasting one: nothing here predicts a future day.

**The metric:** daily rentals, the `cnt` column, the total number of rides recorded on one calendar
day. It is made up of `cnt = casual + registered` (casual riders and registered subscribers), and
the sum holds on every one of the 731 rows, which the script prints. Both parts are kept in the
file, and `cnt` is the column every finding uses.

**Analytical questions:**

| # | Question | Metric | Period or segment | Comparison |
| --- | --- | --- | --- | --- |
| Q1 | How spread out are daily rentals? | mean, median, SD, IQR, skew of `cnt` | all 731 days | mean against median; days against the 1.5 x IQR fences |
| Q2 | Do rentals differ by season? | median `cnt` | the four seasons | each season against Winter, with the days per season |
| Q3 | Do warmer days go with more rentals? | Pearson r of `cnt` and `temp_c` | all 731 days | the correlation and its scatter plot |
| Q4 | How did rentals move across the two years? | mean `cnt` per month | the 24 months, 2011-01 to 2012-12 | peak month against lowest month; 2011 against 2012 |
| Q5 | Does the temperature link hold inside a season? | Pearson r of `cnt` and `temp_c` inside each season | each season | each season's r against the overall r |

## 2. Data check and preparation

Printed by `check_data` and `prepare` in `eda_bike.py`:

- Shape **(731, 16)**; missing values **0**; duplicate rows **0**; `dteday` parsed as a date,
  **731** distinct days from 2011-01-01 to 2012-12-31.
- `cnt = casual + registered` on **every row (True)**.

**Decisions:**

1. **Every row kept, no row removed.** 731 days is the whole published file, and dropping any day
   would break the monthly and seasonal comparisons.
2. **No column dropped.** `instant` is a row number and is left unused but untouched; `atemp`,
   `hum` and `windspeed` stay for anyone who wants them.
3. **New columns added, nothing overwritten:**
   - `season_name` from `season`: 1 = Winter, 2 = Spring, 3 = Summer, 4 = Fall.
   - `weather_name` from `weathersit`: 1 = Clear or partly cloudy, 2 = Mist or cloudy,
     3 = Light rain or snow, 4 = Heavy rain or snow (no day in the file has 4).
   - `temp_c` from the normalised `temp`: the UCI variable table gives
     `temp = (t - tmin) / (tmax - tmin)` with tmin = -8 and tmax = 39, so
     **`temp_c = temp * 47 - 8`**. The same scaling gives `hum_pct = hum * 100` and
     `wind_kmh = windspeed * 67`.
   - `month` (YYYY-MM) and `year_label` (2011, 2012) for the trend.
4. **No values corrected or imputed.** There were no missing values to fill, and no impossible
   values were found.

## 3. Findings

### F1 — Daily rentals are close to symmetric around 4,500 rides

- **Claim:** daily rentals are centred near 4,500 rides and are not strongly skewed.
- **Evidence:** mean **4,504.3**, median **4,548.0**, SD **1,937.2**, Q1 **3,152**, Q3 **5,956**,
  IQR **2,804**, skew **-0.047**; n = **731** days.
- **Figure:** `fig1_cnt_distribution.png` (histogram with KDE, Seaborn).
- **Code:** `insight_1_distribution()` in `eda_bike.py`.
- **Label:** EXPLORATORY.
- **Caveat:** the histogram is lumpy because the two years and the four seasons sit on top of each
  other; a symmetric overall shape does not mean the same shape inside a season.

### F2 — Summer and Fall days have about twice the median rentals of Winter

- **Claim:** season goes with a large difference in median daily rentals.
- **Evidence:** median `cnt` — Winter **2,209.0** (n = **181** days), Spring **4,941.5** (n = **184**),
  Summer **5,353.5** (n = **188**), Fall **4,634.5** (n = **178**). Summer is 2.4 times Winter.
- **Figure:** `fig2_rentals_by_season.png` (bar chart of medians, day counts labelled).
- **Code:** `insight_2_season()` in `eda_bike.py`.
- **Label:** EXPLORATORY.
- **Caveat:** the four seasons are also the four weather regimes and the two years are not evenly
  spread across them, so season and weather cannot be separated here.

### F3 — Warmer days go with more rentals (r = 0.63)

- **Claim:** temperature is associated with daily rentals.
- **Evidence:** Pearson **r = 0.627** between `temp_c` and `cnt`; n = **731** days.
- **Figure:** `fig3_temp_vs_rentals.png` (scatter plot).
- **Code:** `insight_3_temp_vs_cnt()` in `eda_bike.py`.
- **Label:** EXPLORATORY.
- **Caveat:** the relationship flattens above roughly 25 °C and the scatter is wide at every
  temperature; this is one city, two years, daily data, and a correlation is not a cause.

### F4 — Monthly rentals follow the same seasonal shape in both years

- **Claim:** rentals rise into the middle of each year and fall at the ends, in both years.
- **Evidence:** mean `cnt` per month peaks at **7,285.8** in **2012-09** and bottoms at **1,231.9**
  in **2011-01**; the 2011 mean is **3,405.8** against **5,599.9** in 2012; 24 months, 731 days.
- **Figure:** `fig4_monthly_trend.png` (line chart, one point per month).
- **Code:** `insight_4_trend()` in `eda_bike.py`.
- **Label:** EXPLORATORY.
- **Caveat:** 2012 sits above 2011 for the whole year, so part of the upward trend is a
  year-on-year shift in the business, not a seasonal one, and 24 points is a short series.

### F5 — The overall temperature link does not repeat inside Summer

- **Claim:** the strong overall temperature link is largely a seasonal pattern: compared inside a
  season, the link is much weaker in Spring and Fall and absent in Summer.
- **Evidence:** r(`temp_c`, `cnt`) inside each season — Winter **0.669** (n = **181** days),
  Spring **0.477** (n = **184**), Summer **-0.033** (n = **188**), Fall **0.398** (n = **178**),
  against the overall **0.627** (n = 731).
- **Figure:** `fig5_temp_within_season.png` (Seaborn scatter with one colour per season).
- **Code:** `insight_5_temp_within_season()` in `eda_bike.py`.
- **Label:** EXPLORATORY.
- **Caveat:** season is the likely confounder here: warm days cluster in Summer, and Summer days
  are high-rental days for reasons beyond temperature (holidays, weather, daylight). Winter's
  within-season r of 0.669 also shows the picture is not uniform, and 181-188 days per season is
  a small sample for a correlation.

## 4. AI check

The AI assistant was given only the column names, their types and a `describe()` summary, never the
raw rows. One suggestion, copied unchanged:

> "H3 — `weathersit` drives rentals: on days with `weathersit` 3 (light rain or snow) `cnt` should
> be much lower than on clear days, so weather is the main reason rentals fall, and rainy days
> should be excluded from maintenance planning because almost nobody rides."

**The three checks:**

1. **Does the column exist?** Yes — `weathersit` is in the file, with values 1, 2 and 3 only.
2. **Do the numbers and n support it?** Partly. Days: Clear or partly cloudy **463**, Mist or
   cloudy **247**, Light rain or snow **21**. Median `cnt`: **4,844.0**, **4,040.0** and
   **1,817.0**. The direction holds, but the rainy group is **21 days out of 731 (2.9%)**, and the
   comparison against clear-or-misty days (**4,585.5**) mixes two weather groups to get its
   contrast.
3. **Does the wording overclaim?** Yes. "Drives", "the main reason" and "almost nobody rides" are
   causal and absolute claims that 21 days of observational data cannot support, and dropping those
   days would remove the days the manager most needs to plan for.

**Verdict: Rejected** — the direction is real but the claim overstates it, the group is small, and
the recommendation to exclude rainy days would damage the planning decision. A weaker version —
"rain or snow days go with a much lower median, on 21 days" — is defensible as exploratory.

**Findings log**

| ID | Claim (short) | Evidence | Status |
| --- | --- | --- | --- |
| F1 | Rentals are close to symmetric around 4,500 | mean 4,504.3, median 4,548.0, skew -0.047, n = 731 | EXPLORATORY |
| F2 | Summer and Fall run about twice Winter | medians 5,353.5 and 4,634.5 against 2,209.0; n = 188 / 178 / 181 | EXPLORATORY |
| F3 | Warmer days go with more rentals | r = 0.627, n = 731, scatter in fig3 | EXPLORATORY |
| F4 | Same seasonal shape in both years | peak 7,285.8 (2012-09), low 1,231.9 (2011-01); 2011 mean 3,405.8, 2012 mean 5,599.9 | EXPLORATORY |
| F5 | The temperature link is mostly seasonal | within-season r: 0.669 / 0.477 / -0.033 / 0.398 against 0.627 overall | EXPLORATORY |
| AI H3 | Rain drives rentals down and rainy days should be dropped | 21 rainy days, median 1,817.0 against 4,585.5 | Rejected |

## Limitations

1. **Observational data, two years, one city.** Every pattern here is a description of Washington,
   D.C. in 2011-2012; nothing transfers to another city or another year without checking.
2. **Daily, not hourly.** A day aggregates commuting peaks and leisure riding, so a rainy morning
   and a dry evening become one number, and the daily file cannot separate them.
3. **Small groups and short series.** Light rain or snow covers 21 days and each season 178-188
   days; the monthly series is 24 points. Correlations and medians on groups that small are shaky.
4. **Year and season move together.** 2012 is higher than 2011 throughout, so a seasonal pattern
   and a growth trend cannot be separated with two years of data.

## Next steps

1. **Verify the seasonal pattern on a second city or a third year** before rebalancing is planned
   around it, and check whether the Summer temperature result (r = -0.033) repeats.
2. **Verify the weather finding on hourly data** (`hour.csv`), comparing rainy and dry hours inside
   the same month, so weather is not mixed up with season.
3. **Check whether 2012's higher level holds into 2013** with the operations team's own rental
   counts, before any capacity is committed for the next quarter.

## How to reproduce

1. Put `eda_bike.py`, `EDA_REPORT.md`, `day.csv` and the five PNG files in one folder.
2. From that folder run `python eda_bike.py` (or `python3 eda_bike.py`). It needs pandas, numpy,
   matplotlib and seaborn.
3. The script reads `day.csv` by a relative path, prints every number quoted above, and recreates
   `fig1_cnt_distribution.png`, `fig2_rentals_by_season.png`, `fig3_temp_vs_rentals.png`,
   `fig4_monthly_trend.png` and `fig5_temp_within_season.png` with `savefig` at dpi 150 and
   `bbox_inches="tight"`. There are no other inputs and no manual steps.
