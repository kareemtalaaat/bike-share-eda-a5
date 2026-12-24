"""EDA of the daily bike-sharing data: five verified, exploratory insights."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

SEASON_NAMES = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEATHER_NAMES = {
    1: "Clear or partly cloudy",
    2: "Mist or cloudy",
    3: "Light rain or snow",
    4: "Heavy rain or snow",
}


def load_data(path="day.csv"):
    """Read the daily file and parse the date column."""
    return pd.read_csv(path, parse_dates=["dteday"])


def check_data(df):
    """Print the shape, the missing values and the duplicate rows."""
    print("Shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("Date range:", df["dteday"].min().date(), "to", df["dteday"].max().date())
    print("Days:", df["dteday"].nunique())
    parts_match = bool((df["cnt"] == df["casual"] + df["registered"]).all())
    print("cnt equals casual + registered on every row:", parts_match)


def prepare(df):
    """Add the readable season, weather and Celsius temperature columns."""
    df = df.copy()
    df["season_name"] = df["season"].map(SEASON_NAMES)
    df["weather_name"] = df["weathersit"].map(WEATHER_NAMES)
    df["temp_c"] = df["temp"] * 47 - 8
    df["hum_pct"] = df["hum"] * 100
    df["wind_kmh"] = df["windspeed"] * 67
    df["month"] = df["dteday"].dt.to_period("M").astype(str)
    df["year_label"] = df["yr"].map({0: "2011", 1: "2012"})
    return df


def summarise_cnt(df):
    """Describe cnt and count the days outside the 1.5 x IQR fences."""
    cnt = df["cnt"]
    q1 = cnt.quantile(0.25)
    q3 = cnt.quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    outside = df[(cnt < low) | (cnt > high)]
    print("cnt mean:", round(cnt.mean(), 1))
    print("cnt median:", round(cnt.median(), 1))
    print("cnt standard deviation:", round(cnt.std(), 1))
    print("cnt Q1:", round(q1, 1), "Q3:", round(q3, 1), "IQR:", round(iqr, 1))
    print("cnt skew:", round(cnt.skew(), 3))
    print("Lower fence:", round(low, 1), "Upper fence:", round(high, 1))
    print("Days outside the fences:", len(outside))
    if len(outside):
        print(outside[["dteday", "season_name", "weather_name", "cnt"]].to_string(index=False))
    return outside


def insight_1_distribution(df):
    """Figure 1: how daily rentals are distributed."""
    print("F1 median cnt:", round(df["cnt"].median(), 1), "n days:", len(df))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(df["cnt"], bins=30, kde=True, color="#4C72B0", ax=ax)
    ax.axvline(df["cnt"].median(), color="black", linestyle="--", linewidth=1)
    ax.set_title("Daily rentals are close to symmetric, centred on about 4,500 rides")
    ax.set_xlabel("Daily rentals (cnt, number of rides)")
    ax.set_ylabel("Number of days")
    fig.tight_layout()
    fig.savefig("fig1_cnt_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def insight_2_season(df):
    """Figure 2: rentals compared across the four seasons."""
    counts = df["season_name"].value_counts()
    medians = df.groupby("season_name")["cnt"].median()
    print("Days per season:")
    print(counts.to_string())
    print("Median cnt by season:")
    print(medians.round(1).to_string())
    print("Summer median divided by Winter median:", round(medians["Summer"] / medians["Winter"], 1))
    order = ["Winter", "Spring", "Summer", "Fall"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(order, [medians[s] for s in order], color="#55A868")
    for i, s in enumerate(order):
        ax.text(i, medians[s] + 60, f"n={counts[s]}", ha="center", fontsize=9)
    ax.set_title("Summer and Fall days have about twice the median rentals of Winter")
    ax.set_xlabel("Season")
    ax.set_ylabel("Median daily rentals (rides)")
    ax.set_ylim(0, medians.max() * 1.15)
    fig.tight_layout()
    fig.savefig("fig2_rentals_by_season.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def insight_3_temp_vs_cnt(df):
    """Figure 3: the relationship between temperature and rentals."""
    r = df["temp_c"].corr(df["cnt"])
    print("Pearson r temp_c vs cnt:", round(r, 3), "n days:", len(df))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(df["temp_c"], df["cnt"], s=12, alpha=0.6, color="#4C72B0")
    ax.set_title(f"Warmer days go with more rentals (r = {r:.2f})")
    ax.set_xlabel("Temperature (degrees Celsius)")
    ax.set_ylabel("Daily rentals (rides)")
    fig.tight_layout()
    fig.savefig("fig3_temp_vs_rentals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def insight_4_trend(df):
    """Figure 4: monthly rentals across the two years."""
    monthly = df.groupby("month")["cnt"].mean().sort_index()
    print("Monthly mean cnt, first and last three months:")
    print(pd.concat([monthly.head(3), monthly.tail(3)]).round(1).to_string())
    print("Peak month:", monthly.idxmax(), round(monthly.max(), 1))
    print("Lowest month:", monthly.idxmin(), round(monthly.min(), 1))
    print("2011 mean:", round(df[df["yr"] == 0]["cnt"].mean(), 1), "2012 mean:", round(df[df["yr"] == 1]["cnt"].mean(), 1))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(range(len(monthly)), monthly.values, marker="o", color="#C44E52")
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(monthly.index, rotation=60, ha="right", fontsize=7)
    ax.set_title("Monthly rentals follow the same seasonal shape in both years")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean daily rentals per month (rides)")
    fig.tight_layout()
    fig.savefig("fig4_monthly_trend.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def insight_5_temp_within_season(df):
    """Figure 5: temperature and rentals compared inside each season."""
    rows = []
    for season in ["Winter", "Spring", "Summer", "Fall"]:
        part = df[df["season_name"] == season]
        rows.append((season, len(part), part["temp_c"].corr(part["cnt"])))
    table = pd.DataFrame(rows, columns=["season", "n_days", "r"])
    print("Correlation of temp_c and cnt inside each season:")
    print(table.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.scatterplot(data=df, x="temp_c", y="cnt", hue="season_name",
                    hue_order=["Winter", "Spring", "Summer", "Fall"],
                    s=18, alpha=0.65, ax=ax)
    ax.set_title("The overall temperature link (r = 0.63) does not repeat inside Summer")
    ax.set_xlabel("Temperature (degrees Celsius)")
    ax.set_ylabel("Daily rentals (rides)")
    ax.legend(title="Season", fontsize=8, title_fontsize=8)
    fig.tight_layout()
    fig.savefig("fig5_temp_within_season.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def ai_check_numbers(df):
    """Print the numbers the AI hypothesis is tested against."""
    print("Days by weather label:")
    print(df["weather_name"].value_counts().to_string())
    print("Median cnt by weather label:")
    print(df.groupby("weather_name")["cnt"].median().round(1).to_string())
    rainy = df[df["weathersit"] >= 3]
    print("Days with rain or snow:", len(rainy))
    print("Share of days with rain or snow:", round(100 * len(rainy) / len(df), 1), "percent")
    print("Median cnt on rain or snow days:", round(rainy["cnt"].median(), 1))
    print("Median cnt on clear or misty days:", round(df[df["weathersit"] <= 2]["cnt"].median(), 1))


def main():
    """Run the check, the summary and the five insights in order."""
    sns.set_theme(style="whitegrid")
    df = load_data()
    check_data(df)
    df = prepare(df)
    print(df[["dteday", "season_name", "weather_name", "temp_c"]].head(3).to_string(index=False))
    summarise_cnt(df)
    insight_1_distribution(df)
    insight_2_season(df)
    insight_3_temp_vs_cnt(df)
    insight_4_trend(df)
    insight_5_temp_within_season(df)
    ai_check_numbers(df)


if __name__ == "__main__":
    main()
