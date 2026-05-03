from typing import List, Dict

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import seaborn as sns
import streamlit as st

from app import format_number, calculate_video_performance_metrics

# Set a modern style for all plots
plt.style.use('dark_background')  # Matches the app's dark theme
sns.set_palette("coolwarm")  # Use a visually appealing color palette
sns.set_context("notebook", font_scale=1.2)  # Adjust font size for readability


# Visualization Functions
def display_sentiment_analysis(comments: List[Dict]) -> None:
    """
    Display sentiment distribution as a pie chart with percentage labels and shadow effect.
    """
    if not comments:
        st.write("No comments available for analysis.")
        return
    df = pd.DataFrame(comments)
    if "sentiment" not in df.columns:
        st.write("Sentiment analysis not available.")
        return

    st.write("### Sentiment Distribution")
    sentiment_counts = df["sentiment"].value_counts()
    labels = sentiment_counts.index
    sizes = sentiment_counts.values
    colors = sns.color_palette("coolwarm", len(labels))  # Use coolwarm palette for pie chart

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140,
        shadow=True, explode=[0.05] * len(labels)  # Slightly explode all slices for effect
    )
    ax.set_title("Sentiment Distribution of Comments", pad=20, fontsize=16, color="#e0e7ff")

    # Customize text appearance
    for text in texts:
        text.set_color("#e0e7ff")
    for autotext in autotexts:
        autotext.set_color("black")
        autotext.set_fontsize(12)

    st.pyplot(fig)
    st.write("Average Sentiment Score:", df["sentiment_compound"].mean().round(2))


def display_upload_patterns(df: pd.DataFrame) -> None:
    """
    Display upload times as a histogram with a KDE overlay for smoother distribution.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(
        df["Hour"], bins=24, kde=True, ax=ax, color="#26a69a", stat="density",
        alpha=0.6  # Add transparency to histogram bars
    )
    ax.set_title("Upload Times Distribution", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Hour of Day", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Density", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.grid(True, linestyle="--", alpha=0.3)  # Add a subtle grid
    st.pyplot(fig)


def display_performance_metrics(df: pd.DataFrame) -> None:
    """
    Display engagement rate over time as a history graph with shaded area and peak annotations.
    """
    df["Published At"] = pd.to_datetime(df["Published At"]).dt.tz_localize(None)
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot line with shaded area
    sns.lineplot(
        data=df, x="Published At", y="Engagement Rate", marker="o", ax=ax,
        color="#26a69a", linewidth=2.5
    )
    ax.fill_between(
        df["Published At"], df["Engagement Rate"], alpha=0.2, color="#26a69a"
    )

    # Annotate the peak engagement rate
    max_idx = df["Engagement Rate"].idxmax()
    max_date = df.loc[max_idx, "Published At"]
    max_rate = df.loc[max_idx, "Engagement Rate"]
    ax.annotate(
        f"Peak: {max_rate:.2f}%",
        xy=(max_date, max_rate), xytext=(10, 10),
        textcoords="offset points", color="#e0e7ff",
        arrowprops=dict(arrowstyle="->", color="#e0e7ff")
    )

    ax.set_title("Engagement Rate Over Time", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Publish Date", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Engagement Rate (%)", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.xticks(rotation=45)
    st.pyplot(fig)


def display_monthly_metrics(df: pd.DataFrame) -> None:
    """
    Display monthly likes and comments as a grouped bar chart with value annotations.
    """
    monthly_df = df.groupby("Month").agg({"Likes": "sum", "Comments": "sum"}).reset_index()
    monthly_df["Month"] = monthly_df["Month"].astype(str)  # Convert Period to string for plotting

    fig, ax = plt.subplots(figsize=(12, 6))
    monthly_df_melted = monthly_df.melt(id_vars="Month", value_vars=["Likes", "Comments"], var_name="Metric",
                                        value_name="Count")
    sns.barplot(
        data=monthly_df_melted, x="Month", y="Count", hue="Metric", ax=ax,
        palette=["#26a69a", "#2bbbad"]
    )

    # Add value annotations on top of bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:  # Only annotate non-zero bars
            ax.annotate(
                f"{format_number(height)}",
                (p.get_x() + p.get_width() / 2., height),
                ha="center", va="bottom", color="#e0e7ff", fontsize=10
            )

    ax.set_title("Monthly Likes and Comments", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Month", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Count", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.legend(title="Metric", title_fontsize=12, fontsize=10, loc="upper right")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
    plt.xticks(rotation=45)
    st.pyplot(fig)
    st.dataframe(monthly_df)


def display_shorts_analysis(shorts_df: pd.DataFrame) -> None:
    """
    Display top 10 YouTube Shorts as a horizontal bar chart with gradient fill.
    """
    st.subheader("Top 10 YouTube Shorts")
    st.dataframe(shorts_df[["Title", "Likes", "Views", "Engagement Rate"]])

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = sns.barplot(
        y="Title", x="Likes", data=shorts_df, ax=ax,
        palette="coolwarm"  # Gradient color palette
    )

    # Add value annotations at the end of each bar
    for i, bar in enumerate(bars.patches):
        width = bar.get_width()
        ax.text(
            width, bar.get_y() + bar.get_height() / 2,
            f"{format_number(width)}",
            ha="left", va="center", color="#e0e7ff", fontsize=10, x=width + width * 0.02
        )

    ax.set_title("Top Shorts by Likes", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Likes", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Title", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
    st.pyplot(fig)


def display_popular_videos(popular_df: pd.DataFrame) -> None:
    """
    Display top 10 popular videos as a horizontal bar chart with gradient fill.
    """
    st.subheader("Top 10 Popular Videos")
    st.dataframe(popular_df[["Title", "Likes", "Views", "Engagement Rate"]])

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = sns.barplot(
        y="Title", x="Likes", data=popular_df, ax=ax,
        palette="viridis"  # Gradient color palette
    )

    # Add value annotations at the end of each bar
    for i, bar in enumerate(bars.patches):
        width = bar.get_width()
        ax.text(
            width, bar.get_y() + bar.get_height() / 2,
            f"{format_number(width)}",
            ha="left", va="center", color="#e0e7ff", fontsize=10, x=width + width * 0.02
        )

    ax.set_title("Top Videos by Likes", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Likes", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Title", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
    st.pyplot(fig)


def display_live_videos(live_df: pd.DataFrame) -> None:
    """
    Display top 10 live videos as a horizontal bar chart with gradient fill.
    """
    st.subheader("Top 10 Live Videos")
    st.dataframe(live_df[["Title", "Likes", "Views", "Engagement Rate"]])

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = sns.barplot(
        y="Title", x="Likes", data=live_df, ax=ax,
        palette="magma"  # Gradient color palette
    )

    # Add value annotations at the end of each bar
    for i, bar in enumerate(bars.patches):
        width = bar.get_width()
        ax.text(
            width, bar.get_y() + bar.get_height() / 2,
            f"{format_number(width)}",
            ha="left", va="center", color="#e0e7ff", fontsize=10, x=width + width * 0.02
        )

    ax.set_title("Top Live Videos by Likes", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Likes", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Title", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
    st.pyplot(fig)


def compare_channels(video_dfs: Dict[str, pd.DataFrame]) -> None:
    """
    Display channel comparison as a multi-line history graph with grid and annotations.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    for channel_name, video_df in video_dfs.items():
        metrics_df = calculate_video_performance_metrics(video_df)
        metrics_df["Published At"] = pd.to_datetime(metrics_df["Published At"]).dt.tz_localize(None)
        sns.lineplot(
            data=metrics_df, x="Published At", y="Engagement Rate", label=channel_name, ax=ax,
            marker="o", linewidth=2.5
        )
        # Annotate the latest data point for each channel
        latest = metrics_df.iloc[-1]
        ax.annotate(
            f"{channel_name}: {latest['Engagement Rate']:.2f}%",
            xy=(latest["Published At"], latest["Engagement Rate"]),
            xytext=(10, 0), textcoords="offset points",
            color="#e0e7ff", fontsize=10
        )

    ax.set_title("Channel Engagement Rate Comparison", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Publish Date", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Engagement Rate (%)", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(title="Channel", title_fontsize=12, fontsize=10, loc="upper left")
    plt.xticks(rotation=45)
    st.pyplot(fig)