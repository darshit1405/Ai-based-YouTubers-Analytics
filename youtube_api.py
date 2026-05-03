import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker
from typing import List, Dict, Optional
from functools import lru_cache
from io import StringIO
from youtube_api import build_youtube_client, get_channel_id, get_channel_stats, get_video_ids, fetch_video_details, \
    get_video_comments
from data_analysis import analyze_sentiment, calculate_video_performance_metrics, analyze_upload_patterns, \
    create_title_wordcloud
from visualization import display_sentiment_analysis, generate_channel_report, display_upload_patterns, \
    display_performance_metrics
from youtube_analytics_assistant import YouTubeAnalyticsAssistant  # Assuming this is a separate module


# Utility Functions
def format_number(x: float) -> str:
    """Format large numbers into human-readable strings (e.g., 1.5M, 2.3B)."""
    if x >= 1e9:
        return f"{x / 1e9:.1f}B"
    elif x >= 1e6:
        return f"{x / 1e6:.1f}M"
    elif x >= 1e3:
        return f"{x / 1e3:.1f}K"
    return str(int(x))


@lru_cache(maxsize=128)
def fetch_channel_data(youtube, channel_name: str) -> Optional[Dict]:
    """Fetch channel data with caching to avoid redundant API calls."""
    try:
        channel_id = get_channel_id(youtube, channel_name)
        return get_channel_stats(youtube, channel_id) if channel_id else None
    except Exception as e:
        st.error(f"Failed to fetch data for {channel_name}: {e}")
        return None


# Placeholder Visualization Functions (replace with actual implementations if different)
def placeholder_display_sentiment_analysis(comments: List[Dict]) -> None:
    st.bar_chart(pd.DataFrame(comments)['sentiment'].value_counts())
    st.write("Average Sentiment:", pd.DataFrame(comments)['sentiment_compound'].mean().round(2))


def placeholder_display_upload_patterns(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    df['Day'] = df['Published At'].dt.day_name()
    sns.countplot(data=df, x='Day',
                  order=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], ax=ax)
    plt.xticks(rotation=45)
    st.pyplot(fig)


def placeholder_display_performance_metrics(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.lineplot(data=df, x='Published At', y='Engagement Rate', marker='o', ax=ax)
    st.pyplot(fig)


def placeholder_generate_channel_report(video_df: pd.DataFrame, metrics_df: pd.DataFrame) -> str:
    buffer = StringIO()
    buffer.write(f"# Report for {video_df['Channel_name'].iloc[0] if 'Channel_name' in video_df else 'Channel'}\n")
    buffer.write(f"Total Videos: {len(video_df)}\n")
    buffer.write(f"Avg Engagement Rate: {metrics_df['Engagement Rate'].mean():.2f}%\n")
    return buffer.getvalue()


# Main App Logic
def main():
    st.set_page_config(page_title="YouTube Analytics Dashboard", layout="wide")
    st.title("YouTube Channel Analytics Dashboard")

    # API Key Input
    api_key = st.sidebar.text_input("YouTube API Key", type="password", help="Get it from Google Cloud Console")
    youtube = build_youtube_client(api_key) if api_key else None
    if not youtube:
        st.warning("Please enter a valid API key to proceed.")
        return

    # Sidebar Navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Feature", ["Channel Stats", "Video Analysis", "Sentiment Analysis", "AI Insights"])

    # Channel Input
    if page == "Channel Stats":
        channel_names = st.text_area("Enter Channel Names (comma-separated)", help="E.g., MrBeast, PewDiePie")
        stats_options = ["Subscribers", "Views", "Total_videos"]
        selected_stats = st.multiselect("Select stats to visualize:", stats_options, default=["Subscribers"])

        if "channel_data" not in st.session_state:
            st.session_state.channel_data = pd.DataFrame()

        if st.button("Fetch Channel Statistics"):
            with st.spinner("Fetching channel data..."):
                channel_data_list = [fetch_channel_data(youtube, name.strip()) for name in channel_names.split(",") if
                                     name.strip()]
                valid_data = [data for data in channel_data_list if data]
                if valid_data:
                    df = pd.DataFrame(valid_data)
                    df[stats_options] = df[stats_options].apply(pd.to_numeric, errors="coerce")
                    st.session_state.channel_data = df
                    st.dataframe(df.style.format({stat: format_number for stat in stats_options}))
                else:
                    st.warning("No valid channels found.")

        if not st.session_state.channel_data.empty:
            st.subheader("Channel Statistics Visualization")
            for stat in selected_stats:
                fig, ax = plt.subplots(figsize=(10, 5))
                sns.barplot(x="Channel_name", y=stat, data=st.session_state.channel_data, ax=ax, palette="viridis")
                ax.set_title(f"{stat} Count", fontsize=14)
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
                plt.xticks(rotation=45, ha="right")
                st.pyplot(fig)

    # Video Analysis
    elif page == "Video Analysis":
        if st.session_state.get("channel_data", pd.DataFrame()).empty:
            st.warning("Please fetch channel statistics first.")
        elif st.button("Run Intensive Analysis"):
            with st.spinner("Analyzing videos..."):
                for channel in st.session_state.channel_data.itertuples():
                    video_ids = get_video_ids(youtube, channel.playlist_id)
                    if video_ids:
                        video_details = fetch_video_details(youtube, video_ids[:50])
                        video_df = pd.DataFrame(video_details)
                        numeric_cols = ["Views", "Likes", "Comments"]
                        video_df[numeric_cols] = video_df[numeric_cols].apply(pd.to_numeric, errors="coerce")
                        video_df["Engagement Rate"] = (
                                    (video_df["Likes"] + video_df["Comments"]) / video_df["Views"] * 100).round(
                            2).fillna(0)
                        st.session_state[f"video_data_{channel.Channel_name}"] = video_df
                        st.write(f"### Video Data for {channel.Channel_name}")
                        st.dataframe(video_df[["Title", "Views", "Likes", "Comments", "Engagement Rate"]].style.format(
                            {"Engagement Rate": "{:.2f}%", "Views": "{:,.0f}", "Likes": "{:,.0f}",
                             "Comments": "{:,.0f}"}))

    # Sentiment Analysis
    elif page == "Sentiment Analysis":
        video_data_keys = [k for k in st.session_state if k.startswith("video_data_")]
        if not video_data_keys:
            st.warning("Run Video Analysis first to fetch video data.")
        else:
            video_options = {f"{row['Title']} ({k.split('_')[-1]})": (k, row["Video_id"])
                             for k in video_data_keys for _, row in st.session_state[k].iterrows()}
            selected_video = st.selectbox("Select video for sentiment analysis:", list(video_options.keys()))
            if st.button("Analyze Comments"):
                with st.spinner("Fetching and analyzing comments..."):
                    key, video_id = video_options[selected_video]
                    comments = get_video_comments(youtube, video_id)
                    if comments:
                        analyzed_comments = analyze_sentiment(comments)
                        st.session_state[f"sentiment_{video_id}"] = analyzed_comments
                        display_sentiment_analysis(
                            analyzed_comments) if 'display_sentiment_analysis' in globals() else placeholder_display_sentiment_analysis(
                            analyzed_comments)
                    else:
                        st.warning("No comments found.")

    # AI Insights
    elif page == "AI Insights":
        video_data_keys = [k for k in st.session_state if k.startswith("video_data_")]
        if not video_data_keys:
            st.warning("Run Video Analysis first to fetch video data.")
        else:
            st.subheader("AI-Powered Insights")
            for key in video_data_keys:
                channel_name = key.split("video_data_")[-1]
                video_df = st.session_state[key]
                assistant = YouTubeAnalyticsAssistant(video_df,
                                                      get_video_comments(youtube, video_df['Video_id'].iloc[0]))

                # Performance Metrics
                metrics_df = assistant.calculate_performance_metrics()
                col1, col2, col3 = st.columns(3)
                col1.metric("Avg Engagement Rate", f"{metrics_df['Engagement Rate'].mean():.2f}%")
                col2.metric("Avg Like Rate", f"{metrics_df['Like Rate'].mean():.2f}%")
                col3.metric("Avg Comment Rate", f"{metrics_df['Comment Rate'].mean():.2f}%")
                display_performance_metrics(
                    metrics_df) if 'display_performance_metrics' in globals() else placeholder_display_performance_metrics(
                    video_df)

                # Upload Patterns
                st.write("### Upload Patterns")
                pattern_df = assistant.analyze_upload_patterns()
                display_upload_patterns(
                    pattern_df) if 'display_upload_patterns' in globals() else placeholder_display_upload_patterns(
                    video_df)
                st.write("Optimal Publish Time:", assistant.suggest_optimal_publish_time())

                # Word Cloud
                st.write("### Title Word Cloud")
                wordcloud = assistant.create_wordcloud()
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)

                # AI Features
                st.write("### Video Performance Prediction")
                pred_df, metrics = assistant.predict_video_performance()
                if not pred_df.empty:
                    st.write(f"Prediction Accuracy (R²): {metrics['r2']:.2f}")
                    st.dataframe(pred_df.style.format({"Actual Views": "{:,.0f}", "Predicted Views": "{:,.0f}"}))

                st.write("### Viral Potential")
                viral_df = assistant.predict_viral_potential()
                st.dataframe(viral_df.style.format({"Viral Score": "{:.2f}"}))

                st.write("### Content Ideas")
                for idea in assistant.generate_content_ideas():
                    st.write(f"- {idea}")

                # Report
                if st.button(f"Generate Report for {channel_name}", key=f"report_{channel_name}"):
                    report = generate_channel_report(video_df,
                                                     metrics_df) if 'generate_channel_report' in globals() else placeholder_generate_channel_report(
                        video_df, metrics_df)
                    st.download_button("Download Report", report, f"{channel_name}_report.md", mime="text/markdown",
                                       key=f"download_{channel_name}")


if __name__ == "__main__":
    main()