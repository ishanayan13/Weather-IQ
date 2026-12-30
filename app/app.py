<<<<<<< HEAD
"""WeatherIQ multi-page Streamlit application entrypoint."""

import streamlit as st

st.set_page_config(
    page_title="WeatherIQ | Smart Weather Intelligence",
    page_icon=":material/sunny:",
    layout="wide",
)

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Climate overview",
            icon=":material/dashboard:",
            default=True,
            help=(
                "Executive climate summary for Greater Noida (2010-2019): key KPIs, "
                "annual temperature and rainfall trends, monthly climatology, and automated insights."
            ),
        ),
        st.Page(
            "app_pages/trends.py",
            title="Trends & correlations",
            icon=":material/analytics:",
            help=(
                "Explore seasonal profiles, year-over-year daily temperature overlays, "
                "humidity and wind patterns, and feature correlations."
            ),
        ),
        st.Page(
            "app_pages/extremes.py",
            title="Extremes & risk",
            icon=":material/warning:",
            help=(
                "Analyze composite weather risk scores, multi-hazard thresholds, "
                "consecutive heatwave and dry spells, and severe weather event logs."
            ),
        ),
        st.Page(
            "app_pages/intelligence.py",
            title="Predictive intelligence",
            icon=":material/query_stats:",
            help=(
                "Inspect chronological out-of-sample ML benchmarks (2018-2019) and simulate "
                "next-day temperature, rainfall probability, and risk tier."
            ),
        ),
        st.Page(
            "app_pages/explorer.py",
            title="Data & reports",
            icon=":material/table_chart:",
            help=(
                "Inspect data quality audits, filter and export daily observations, "
                "and browse saved visualization charts and analysis reports."
            ),
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
=======

import streamlit as st
import pandas as pd
import os

# =========================================
# 1. PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="WeatherIQ | Weather Analytics",
    page_icon="🌦️",
    layout="wide"
)

# =========================================
# 2. CUSTOM DESIGN
# =========================================

st.markdown("""
<style>

.main {
    background-color: #f5f8fc;
}

.block-container {
    padding-top: 2rem;
}

h1 {
    color: #123b63;
}

h2, h3 {
    color: #24527a;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e3eaf2;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# 3. LOAD DATASET
# =========================================

DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "dataset",
    "WeatherIQ_Final_Analysis.csv.csv"
)

@st.cache_data
def load_data(path):
    data = pd.read_csv(path)
    data['time'] = pd.to_datetime(data['time'])
    return data

df = load_data(DATA_PATH)

# =========================================
# 4. HEADER
# =========================================

st.title("🌦️ WeatherIQ")
st.subheader("Smart Weather Intelligence & Analytics")

st.write(
    "An interactive historical weather analytics dashboard "
    "for Greater Noida, India (2010–2019)."
)

st.divider()

# =========================================
# 5. SIDEBAR FILTERS
# =========================================

st.sidebar.title("⚙️ Dashboard Filters")

years = sorted(df['time'].dt.year.unique())

selected_year = st.sidebar.selectbox(
    "Select Year",
    years
)

year_df = df[
    df['time'].dt.year == selected_year
].copy()

months = sorted(year_df['time'].dt.month.unique())

month_names = {
    i: pd.Timestamp(2020, i, 1).strftime("%B")
    for i in range(1, 13)
}

selected_months = st.sidebar.multiselect(
    "Select Months",
    months,
    default=months,
    format_func=lambda x: month_names[x]
)

filtered_df = year_df[
    year_df['time'].dt.month.isin(selected_months)
].copy()

st.sidebar.info(
    f"Selected Year: {selected_year}"
)

st.sidebar.write(
    f"Records: {len(filtered_df)}"
)

if filtered_df.empty:
    st.warning("Please select at least one month.")
    st.stop()

# =========================================
# 6. WEATHER OVERVIEW
# =========================================

st.header("📊 Weather Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Average Temperature",
        f"{filtered_df['temperature_2m_mean (°C)'].mean():.1f} °C"
    )

with col2:
    st.metric(
        "Maximum Temperature",
        f"{filtered_df['temperature_2m_max (°C)'].max():.1f} °C"
    )

with col3:
    st.metric(
        "Total Rainfall",
        f"{filtered_df['rain_sum (mm)'].sum():.1f} mm"
    )

with col4:
    st.metric(
        "Average Humidity",
        f"{filtered_df['relative_humidity_2m_mean (%)'].mean():.1f}%"
    )

# =========================================
# 7. TEMPERATURE ANALYSIS
# =========================================

st.divider()
st.header("🌡️ Temperature Analysis")

temperature_data = filtered_df.set_index('time')[
    [
        'temperature_2m_mean (°C)',
        'temperature_2m_max (°C)',
        'temperature_2m_min (°C)'
    ]
]

st.line_chart(temperature_data)

# =========================================
# 8. MONTHLY TEMPERATURE TREND
# =========================================

st.subheader("📅 Monthly Average Temperature")

monthly_temp = (
    filtered_df
    .set_index('time')['temperature_2m_mean (°C)']
    .resample('ME')
    .mean()
    .dropna()
)

st.bar_chart(monthly_temp)

# =========================================
# 9. RAINFALL ANALYSIS
# =========================================

st.divider()
st.header("🌧️ Rainfall Analysis")

rainfall_data = filtered_df.set_index('time')[
    'rain_sum (mm)'
]

st.bar_chart(rainfall_data)

# Monthly rainfall

st.subheader("Monthly Rainfall")

monthly_rain = (
    filtered_df
    .set_index('time')['rain_sum (mm)']
    .resample('ME')
    .sum()
    .dropna()
)

st.bar_chart(monthly_rain)

# =========================================
# 10. HUMIDITY ANALYSIS
# =========================================

st.divider()
st.header("💧 Humidity Analysis")

humidity_data = filtered_df.set_index('time')[
    'relative_humidity_2m_mean (%)'
]

st.line_chart(humidity_data)

# =========================================
# 11. WIND SPEED ANALYSIS
# =========================================

st.divider()
st.header("💨 Wind Speed Analysis")

wind_data = filtered_df.set_index('time')[
    'wind_speed_10m_max (km/h)'
]

st.line_chart(wind_data)

# =========================================
# 12. EXTREME WEATHER DETECTION
# =========================================

st.divider()
st.header("🔥 Extreme Weather Detection")

filtered_df['Extreme_Heat'] = (
    filtered_df['temperature_2m_max (°C)'] >= 40
)

filtered_df['Heavy_Rain'] = (
    filtered_df['rain_sum (mm)'] >= 50
)

filtered_df['Strong_Wind'] = (
    filtered_df['wind_speed_10m_max (km/h)'] >= 40
)

heat_days = int(filtered_df['Extreme_Heat'].sum())
rain_days = int(filtered_df['Heavy_Rain'].sum())
wind_days = int(filtered_df['Strong_Wind'].sum())

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Extreme Heat Days", heat_days)

with col2:
    st.metric("Heavy Rain Days", rain_days)

with col3:
    st.metric("Strong Wind Days", wind_days)

# =========================================
# 13. WEATHER RISK CALCULATION
# =========================================

def calculate_risk(row):

    score = 0

    if row['temperature_2m_max (°C)'] >= 40:
        score += 2

    if row['rain_sum (mm)'] >= 50:
        score += 2

    if row['wind_speed_10m_max (km/h)'] >= 40:
        score += 1

    if score >= 3:
        return "High Risk"

    elif score >= 1:
        return "Moderate Risk"

    else:
        return "Low Risk"


filtered_df['Weather_Risk'] = filtered_df.apply(
    calculate_risk,
    axis=1
)

# =========================================
# 14. WEATHER RISK ANALYSIS
# =========================================

st.divider()
st.header("⚠️ Weather Risk Analysis")

risk_counts = (
    filtered_df['Weather_Risk']
    .value_counts()
    .reindex(
        ["Low Risk", "Moderate Risk", "High Risk"],
        fill_value=0
    )
)

st.bar_chart(risk_counts)

risk_percentage = (
    filtered_df['Weather_Risk']
    .value_counts(normalize=True) * 100
)

st.subheader("Risk Percentage")

st.dataframe(
    risk_percentage.round(2).rename("Percentage (%)"),
    use_container_width=True
)

# =========================================
# 15. HIGH RISK DAYS
# =========================================

st.divider()
st.header("🚨 High Risk Weather Days")

high_risk_days = filtered_df[
    filtered_df['Weather_Risk'] == "High Risk"
]

if not high_risk_days.empty:

    st.warning(
        f"{len(high_risk_days)} high-risk days found "
        f"for the selected period."
    )

    st.dataframe(
        high_risk_days[
            [
                'time',
                'temperature_2m_max (°C)',
                'rain_sum (mm)',
                'wind_speed_10m_max (km/h)',
                'Weather_Risk'
            ]
        ],
        use_container_width=True
    )

else:
    st.success("No high-risk days found in this period.")

# =========================================
# 16. AUTOMATIC WEATHER INSIGHTS
# =========================================

st.divider()
st.header("💡 Automatic Weather Insights")

avg_temp = filtered_df[
    'temperature_2m_mean (°C)'
].mean()

max_temp = filtered_df[
    'temperature_2m_max (°C)'
].max()

total_rain = filtered_df[
    'rain_sum (mm)'
].sum()

avg_humidity = filtered_df[
    'relative_humidity_2m_mean (%)'
].mean()

avg_wind = filtered_df[
    'wind_speed_10m_max (km/h)'
].mean()

st.info(
    f"Average temperature was {avg_temp:.1f} °C."
)

if avg_temp >= 30:
    st.warning("The selected period was generally hot.")
else:
    st.success("The average temperature was below 30 °C.")

st.write(f"🔥 Highest temperature: {max_temp:.1f} °C")

st.write(f"🌧️ Total rainfall: {total_rain:.1f} mm")

st.write(f"💧 Average humidity: {avg_humidity:.1f}%")

st.write(f"💨 Average maximum wind speed: {avg_wind:.1f} km/h")

# =========================================
# 17. DATASET PREVIEW
# =========================================

st.divider()
st.header("📁 Dataset Preview")

st.dataframe(
    filtered_df,
    use_container_width=True
)

st.write(
    f"Total Records: {len(filtered_df)}"
)

# =========================================
# 18. DOWNLOAD DATASET
# =========================================

st.divider()
st.header("⬇️ Download Weather Data")

csv_data = filtered_df.to_csv(
    index=False
).encode('utf-8')

st.download_button(
    label="📥 Download Filtered Weather Data",
    data=csv_data,
    file_name=f"WeatherIQ_{selected_year}.csv",
    mime="text/csv"
)

# =========================================
# 19. PROJECT INFORMATION
# =========================================

with st.expander("ℹ️ About WeatherIQ"):

    st.write("""
    WeatherIQ is a historical weather analytics project.

    Project Location: Greater Noida, India

    Dataset Period: 2010–2019

    Technologies Used:
    - Python
    - Pandas
    - Streamlit
    - Data Visualization
    - Weather Risk Analysis

    The risk categories use simple project-defined thresholds.
    They are not official weather alerts or validated forecasts.
    """)

# =========================================
# 20. FOOTER
# =========================================

st.divider()

st.caption(
    "WeatherIQ | Smart Weather Intelligence & Analytics"
)

st.caption(
    "Historical Weather Dataset | Greater Noida | 2010–2019"
)

st.success("WeatherIQ Dashboard Loaded Successfully! 🎉")
>>>>>>> 7a7f044273ccdd21255ec9ec355bc8c6f91fb1ad
