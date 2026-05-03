import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker
from typing import List, Dict, Optional
from io import StringIO
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from nltk.corpus import stopwords
import nltk
import re
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import time
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
from datetime import datetime, timedelta
import os
import json

# Download stopwords for NLTK
nltk.download('stopwords')
STOPWORDS = set(stopwords.words('english'))

# Initialize Sentiment Analyzer
analyzer = SentimentIntensityAnalyzer()

# Set page configuration
st.set_page_config(page_title="YouTube Analytics Dashboard", layout="wide")

# Custom CSS (unchanged)
custom_css = """
    <style>
        .stApp {
            background: linear-gradient(135deg, #1e3c72, #2a5298, #4b3f72);
            background-size: cover;
            background-attachment: fixed;
            color: #ffffff;
        }
        .sidebar .sidebar-content {
            background-color: rgba(0, 0, 0, 0.7);
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.3);
        }
        .css-1d391kg {
            font-size: 2.5em;
            font-weight: bold;
            text-align: center;
            color: #e0e7ff;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.5);
        }
        .stButton>button {
            background-color: #26a69a;
            color: white;
            border: none;
            border-radius: 5px;
            padding: 10px 20px;
            transition: all 0.3s ease;
        }
        .stButton>button:hover {
            background-color: #2bbbad;
            transform: scale(1.05);
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
        }
        .stTextInput>div>input, .stSelectbox>div>select {
            background-color: rgba(255, 255, 255, 0.1);
            border: 1px solid #4b3f72;
            border-radius: 5px;
            color: #ffffff;
        }
        .stTextInput>div>input:focus, .stSelectbox>div>select:focus {
            border-color: #26a69a;
            box-shadow: 0 0 5px rgba(38, 166, 154, 0.5);
        }
        .stDataFrame {
            background-color: rgba(255, 255, 255, 0.05);
            border-radius: 5px;
            padding: 10px;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.3);
        }
        .css-1aumxhk {
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.3);
        }
        .stWarning, .stError {
            background-color: rgba(255, 0, 0, 0.1);
            border-left: 5px solid #ff4444;
            padding: 10px;
            border-radius: 5px;
        }
        ::-webkit-scrollbar {
            width: 10px;
        }
        ::-webkit-scrollbar-track {
            background: #2a5298;
            border-radius: 5px;
        }
        ::-webkit-scrollbar-thumb {
            background: #26a69a;
            border-radius: 5px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #2bbbad;
        }
    </style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Files to store history
API_KEY_HISTORY_FILE = "api_key_history.json"
CHANNEL_HISTORY_FILE = "channel_history.json"
CHANNEL_ID_CACHE_FILE = "channel_id_cache.json"

# Ensure directories exist
os.makedirs(os.path.dirname(API_KEY_HISTORY_FILE) or ".", exist_ok=True)
os.makedirs(os.path.dirname(CHANNEL_HISTORY_FILE) or ".", exist_ok=True)
os.makedirs(os.path.dirname(CHANNEL_ID_CACHE_FILE) or ".", exist_ok=True)

# Quota tracking (unchanged)
DAILY_QUOTA_LIMIT = 10000  # Default YouTube API quota
QUOTA_COST_SEARCH = 100  # Cost of a search.list request
if 'quota_used' not in st.session_state:
    st.session_state.quota_used = 0  # Track quota usage in session state


# Load/Save History Functions (unchanged)
def load_api_key_history() -> list:
    if os.path.exists(API_KEY_HISTORY_FILE):
        try:
            with open(API_KEY_HISTORY_FILE, "r") as f:
                data = json.load(f)
                if data and isinstance(data, list):
                    corrected_data = []
                    for entry in data:
                        if isinstance(entry, str):
                            corrected_data.append({"key": entry, "timestamp": datetime.now().isoformat()})
                        elif isinstance(entry, dict) and "key" in entry:
                            corrected_data.append(entry)
                        else:
                            continue
                    return corrected_data
            st.warning("Corrupted or outdated API key history file. Converting to new format.")
            return []
        except json.JSONDecodeError:
            st.warning("Corrupted API key history file. Starting fresh.")
            return []
    return []


def save_api_key_history(history: list) -> None:
    try:
        with open(API_KEY_HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=4)
    except Exception as e:
        st.error(f"Failed to save API key history: {e}")


def load_channel_history() -> list:
    if os.path.exists(CHANNEL_HISTORY_FILE):
        try:
            with open(CHANNEL_HISTORY_FILE, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            st.warning("Corrupted channel history file. Starting fresh.")
            return []
    return []


def save_channel_history(history: list) -> None:
    try:
        with open(CHANNEL_HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=4)
    except Exception as e:
        st.error(f"Failed to save channel history: {e}")


# Load/Save Channel ID Cache (unchanged)
def load_channel_id_cache() -> dict:
    if os.path.exists(CHANNEL_ID_CACHE_FILE):
        try:
            with open(CHANNEL_ID_CACHE_FILE, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            st.warning("Corrupted channel ID cache file. Starting fresh.")
            return {}
    return {}


def save_channel_id_cache(cache: dict) -> None:
    try:
        with open(CHANNEL_ID_CACHE_FILE, "w") as f:
            json.dump(cache, f, indent=4)
    except Exception as e:
        st.error(f"Failed to save channel ID cache: {e}")


# Initialize the cache in session state (unchanged)
if 'channel_id_cache' not in st.session_state:
    st.session_state.channel_id_cache = load_channel_id_cache()


# YouTube API Functions (unchanged)
def build_youtube_client(api_key: str) -> Optional[object]:
    try:
        return build("youtube", "v3", developerKey=api_key)
    except Exception as e:
        st.error(f"Failed to build YouTube client: {e}")
        return None


def get_channel_id(youtube, channel_name: str) -> Optional[str]:
    global DAILY_QUOTA_LIMIT, QUOTA_COST_SEARCH
    channel_name_lower = channel_name.lower()
    if channel_name_lower in st.session_state.channel_id_cache:
        return st.session_state.channel_id_cache[channel_name_lower]

    if st.session_state.quota_used + QUOTA_COST_SEARCH > DAILY_QUOTA_LIMIT:
        st.error(
            f"Cannot fetch channel ID for {channel_name}: Quota limit of {DAILY_QUOTA_LIMIT} units exceeded. Current usage: {st.session_state.quota_used} units.")
        return None
    try:
        request = youtube.search().list(part="id", q=channel_name, type="channel", maxResults=1)
        response = request.execute()
        st.session_state.quota_used += QUOTA_COST_SEARCH
        if response.get("items"):
            channel_id = response["items"][0]["id"]["channelId"]
            stats = get_channel_stats(youtube, channel_id)
            if stats and channel_name_lower in stats["Channel_name"].lower():
                st.session_state.channel_id_cache[channel_name_lower] = channel_id
                save_channel_id_cache(st.session_state.channel_id_cache)
                return channel_id
        return None
    except HttpError as e:
        st.error(f"Error fetching channel ID for {channel_name}: {str(e)}")
        if e.resp.status == 403 and "quotaExceeded" in str(e):
            st.session_state.quota_used = DAILY_QUOTA_LIMIT
        return None


def get_channel_stats(youtube, channel_id: str) -> Optional[Dict]:
    try:
        request = youtube.channels().list(part="snippet,statistics,contentDetails", id=channel_id)
        response = request.execute()
        if response.get("items"):
            channel = response["items"][0]
            return {
                "Channel_name": channel["snippet"]["title"],
                "Subscribers": int(channel["statistics"]["subscriberCount"]),
                "Views": int(channel["statistics"]["viewCount"]),
                "Total_videos": int(channel["statistics"]["videoCount"]),
                "playlist_id": channel["contentDetails"]["relatedPlaylists"]["uploads"]
            }
        return None
    except HttpError as e:
        st.error(f"Error fetching stats for channel ID {channel_id}: {str(e)}")
        return None


def get_video_ids(youtube, playlist_id: str) -> List[str]:
    try:
        video_ids = []
        request = youtube.playlistItems().list(part="contentDetails", playlistId=playlist_id, maxResults=50)
        while request:
            response = request.execute()
            video_ids.extend(item["contentDetails"]["videoId"] for item in response["items"])
            request = youtube.playlistItems().list_next(request, response)
            time.sleep(0.1)
        return video_ids
    except HttpError as e:
        st.error(f"Error fetching video IDs: {str(e)}")
        return []


def fetch_video_details(youtube, video_ids: List[str]) -> List[Dict]:
    try:
        videos = []
        for i in range(0, len(video_ids), 50):
            request = youtube.videos().list(part="snippet,statistics,contentDetails", id=",".join(video_ids[i:i + 50]))
            response = request.execute()
            for item in response["items"]:
                duration = item["contentDetails"]["duration"]
                duration_sec = pd.Timedelta(duration).total_seconds()
                is_short = duration_sec <= 60
                is_live = "liveBroadcastContent" in item["snippet"] and item["snippet"][
                    "liveBroadcastContent"] == "live"
                videos.append({
                    "Video_id": item["id"],
                    "Title": item["snippet"]["title"],
                    "Views": int(item["statistics"].get("viewCount", 0)),
                    "Likes": int(item["statistics"].get("likeCount", 0)),
                    "Comments": int(item["statistics"].get("commentCount", 0)),
                    "Published At": pd.to_datetime(item["snippet"]["publishedAt"]),
                    "Duration": duration_sec,
                    "Is_Short": is_short,
                    "Is_Live": is_live
                })
            time.sleep(0.1)
        return videos
    except HttpError as e:
        st.error(f"Error fetching video details: {str(e)}")
        return []


def get_video_comments(youtube, video_id: str) -> List[Dict]:
    try:
        comments = []
        request = youtube.commentThreads().list(part="snippet", videoId=video_id, maxResults=20, textFormat="plainText")
        response = request.execute()
        for item in response["items"]:
            comment = item["snippet"]["topLevelComment"]["snippet"]
            text = comment["textDisplay"]
            sentiment_scores = analyzer.polarity_scores(text)
            compound = sentiment_scores["compound"]
            sentiment = "Positive" if compound >= 0.05 else "Negative" if compound <= -0.05 else "Neutral"
            comments.append({"text": text, "sentiment": sentiment, "sentiment_compound": compound})
        return comments
    except HttpError as e:
        st.error(f"Error fetching comments: {str(e)}")
        return []


# Data Analysis Functions
def analyze_sentiment(comments: List[Dict]) -> List[Dict]:
    return comments


def calculate_video_performance_metrics(video_df: pd.DataFrame) -> pd.DataFrame:
    df = video_df.copy()
    df["Like Rate"] = (df["Likes"] / df["Views"].replace(0, 1) * 100).round(2)
    df["Comment Rate"] = (df["Comments"] / df["Views"].replace(0, 1) * 100).round(2)
    df["Engagement Rate"] = ((df["Likes"] + df["Comments"]) / df["Views"].replace(0, 1) * 100).round(2)
    return df


def analyze_upload_patterns(video_df: pd.DataFrame) -> pd.DataFrame:
    df = video_df.copy()
    df["Hour"] = df["Published At"].dt.hour
    df["Month"] = df["Published At"].dt.to_period("M")
    return df


def create_title_wordcloud(video_df: pd.DataFrame):
    text = " ".join(video_df["Title"].astype(str))
    return WordCloud(width=800, height=400, background_color="black").generate(text)


def get_shorts_analysis(video_df: pd.DataFrame) -> pd.DataFrame:
    return video_df[video_df["Is_Short"]].sort_values("Likes", ascending=False).head(10)


def get_popular_videos(video_df: pd.DataFrame) -> pd.DataFrame:
    return video_df[~video_df["Is_Short"] & ~video_df["Is_Live"]].sort_values("Likes", ascending=False).head(10)


def get_popular_live_videos(video_df: pd.DataFrame) -> pd.DataFrame:
    return video_df[video_df["Is_Live"]].sort_values("Likes", ascending=False).head(10)


# Visualization Functions
plt.style.use('dark_background')
sns.set_palette("coolwarm")
sns.set_context("notebook", font_scale=1.2)


def display_sentiment_analysis(comments: List[Dict]) -> None:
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
    colors = sns.color_palette("coolwarm", len(labels))

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140,
        shadow=True, explode=[0.05] * len(labels)
    )
    ax.set_title("Sentiment Distribution of Comments", pad=20, fontsize=16, color="#e0e7ff")

    for text in texts:
        text.set_color("#e0e7ff")
    for autotext in autotexts:
        autotext.set_color("black")
        autotext.set_fontsize(12)

    st.pyplot(fig)
    st.write("Average Sentiment Compound:", df["sentiment_compound"].mean().round(2))


def display_upload_patterns(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(
        df["Hour"], bins=24, kde=True, ax=ax, color="#26a69a", stat="density",
        alpha=0.6
    )
    ax.set_title("Upload Times Distribution", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Hour of Day", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Density", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.grid(True, linestyle="--", alpha=0.3)
    st.pyplot(fig)


def display_performance_metrics(df: pd.DataFrame) -> None:
    df["Published At"] = pd.to_datetime(df["Published At"]).dt.tz_localize(None)
    fig, ax = plt.subplots(figsize=(12, 6))

    sns.lineplot(
        data=df, x="Published At", y="Engagement Rate", marker="o", ax=ax,
        color="#26a69a", linewidth=2.5
    )
    ax.fill_between(
        df["Published At"], df["Engagement Rate"], alpha=0.2, color="#26a69a"
    )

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
    monthly_df = df.groupby("Month").agg({"Likes": "sum", "Comments": "sum"}).reset_index()
    monthly_df["Month"] = monthly_df["Month"].astype(str)

    fig, ax = plt.subplots(figsize=(12, 6))
    monthly_df_melted = monthly_df.melt(id_vars="Month", value_vars=["Likes", "Comments"], var_name="Metric",
                                        value_name="Count")
    sns.barplot(data=monthly_df_melted, x="Month", y="Count", hue="Metric", ax=ax, palette=["#26a69a", "#2bbbad"],
                legend=True)

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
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
    st.subheader("Top 10 YouTube Shorts")
    st.dataframe(shorts_df[["Title", "Likes", "Views", "Engagement Rate"]])

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = sns.barplot(y="Title", x="Likes", data=shorts_df, ax=ax, hue="Title", legend=False, palette="coolwarm")

    for i, bar in enumerate(bars.patches):
        width = bar.get_width()
        ax.text(
            width + width * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{format_number(width)}",
            ha="left", va="center", color="#e0e7ff", fontsize=10
        )

    ax.set_title("Top Shorts by Likes", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Likes", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Title", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
    st.pyplot(fig)


def display_popular_videos(popular_df: pd.DataFrame) -> None:
    st.subheader("Top 10 Popular Videos")
    st.dataframe(popular_df[["Title", "Likes", "Views", "Engagement Rate"]])

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = sns.barplot(y="Title", x="Likes", data=popular_df, ax=ax, hue="Title", legend=False, palette="viridis")

    for i, bar in enumerate(bars.patches):
        width = bar.get_width()
        ax.text(
            width + width * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{format_number(width)}",
            ha="left", va="center", color="#e0e7ff", fontsize=10
        )

    ax.set_title("Top Videos by Likes", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Likes", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Title", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
    st.pyplot(fig)


def display_live_videos(live_df: pd.DataFrame) -> None:
    st.subheader("Top 10 Live Videos")
    st.dataframe(live_df[["Title", "Likes", "Views", "Engagement Rate"]])

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = sns.barplot(y="Title", x="Likes", data=live_df, ax=ax, hue="Title", legend=False, palette="magma")

    for i, bar in enumerate(bars.patches):
        width = bar.get_width()
        ax.text(
            width + width * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{format_number(width)}",
            ha="left", va="center", color="#e0e7ff", fontsize=10
        )

    ax.set_title("Top Live Videos by Likes", fontsize=16, color="#e0e7ff")
    ax.set_xlabel("Likes", fontsize=12, color="#e0e7ff")
    ax.set_ylabel("Title", fontsize=12, color="#e0e7ff")
    ax.tick_params(colors="#e0e7ff")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
    st.pyplot(fig)


def compare_channels(video_dfs: Dict[str, pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))

    for channel_name, video_df in video_dfs.items():
        metrics_df = calculate_video_performance_metrics(video_df)
        metrics_df["Published At"] = pd.to_datetime(metrics_df["Published At"]).dt.tz_localize(None)
        sns.lineplot(
            data=metrics_df, x="Published At", y="Engagement Rate", label=channel_name, ax=ax,
            marker="o", linewidth=2.5
        )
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


def generate_channel_report(video_df: pd.DataFrame, metrics_df: pd.DataFrame) -> str:
    buffer = StringIO()
    buffer.write(f"# Channel Analytics Report\n")
    buffer.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    buffer.write(f"Total Videos: {len(video_df)}\n")
    buffer.write(f"Average Views: {video_df['Views'].mean():,.0f}\n")
    buffer.write(f"Average Likes: {video_df['Likes'].mean():,.0f}\n")
    buffer.write(f"Average Engagement Rate: {metrics_df['Engagement Rate'].mean():.2f}%\n")
    buffer.write(f"Optimal Publish Time: {YouTubeAnalyticsAssistant(video_df, []).suggest_optimal_publish_time()}\n")
    return buffer.getvalue()


def generate_historical_subscriber_data(current_subscribers: int, years: int) -> pd.DataFrame:
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years * 365)
    dates = pd.date_range(start=start_date, end=end_date, freq='ME')
    initial_subscribers = current_subscribers * 0.01
    growth_rate = 0.05
    subscribers = [min(int(initial_subscribers * (2.71828 ** (growth_rate * i))), current_subscribers)
                   for i in range(len(dates))]
    return pd.DataFrame({"Date": dates, "Subscribers": subscribers})


def display_subscriber_growth(channel_data: pd.DataFrame, years: int) -> None:
    st.subheader(f"Subscriber Growth Over Last {years} Years")
    for _, channel in channel_data.iterrows():
        history_df = generate_historical_subscriber_data(channel["Subscribers"], years)
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.lineplot(
            data=history_df, x="Date", y="Subscribers", marker="o", ax=ax,
            color="#26a69a", linewidth=2.5
        )
        ax.fill_between(
            history_df["Date"], history_df["Subscribers"], alpha=0.2, color="#26a69a"
        )
        latest = history_df.iloc[-1]
        ax.annotate(
            f"Current: {format_number(latest['Subscribers'])}",
            xy=(latest["Date"], latest["Subscribers"]),
            xytext=(10, 0), textcoords="offset points",
            color="#e0e7ff", fontsize=10
        )
        ax.set_title(f"Subscriber Growth for {channel['Channel_name']}", fontsize=16, color="#e0e7ff")
        ax.set_xlabel("Date", fontsize=12, color="#e0e7ff")
        ax.set_ylabel("Subscribers", fontsize=12, color="#e0e7ff")
        ax.tick_params(colors="#e0e7ff")
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
        ax.grid(True, linestyle="--", alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)


# YouTubeAnalyticsAssistant Class (unchanged)
class YouTubeAnalyticsAssistant:
    def __init__(self, video_df: pd.DataFrame, comments: List[Dict[str, str]]):
        self.video_df = video_df.copy()
        self.comments = comments

    def analyze_sentiment(self) -> List[Dict[str, str]]:
        return analyze_sentiment(self.comments)

    def calculate_performance_metrics(self) -> pd.DataFrame:
        return calculate_video_performance_metrics(self.video_df)

    def analyze_upload_patterns(self) -> pd.DataFrame:
        return analyze_upload_patterns(self.video_df)

    def create_wordcloud(self):
        return create_title_wordcloud(self.video_df)

    def predict_video_performance(self) -> tuple[pd.DataFrame, Dict[str, float]]:
        df = self.video_df.copy()
        features = ['Likes', 'Comments', 'Engagement Rate']
        target = 'Views'
        df = df.dropna(subset=features + [target])
        if df.empty:
            return pd.DataFrame(), {"mse": float('inf'), "r2": -float('inf')}
        X, y = df[features], df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        return pd.DataFrame({'Actual Views': y_test, 'Predicted Views': y_pred}), {
            "mse": mean_squared_error(y_test, y_pred), "r2": r2_score(y_test, y_pred)}

    def content_optimization(self) -> tuple[List[str], List[str]]:
        sentiment_analysis = self.analyze_sentiment()
        positive_comments = [c['text'] for c in sentiment_analysis if c['sentiment'] == 'Positive']
        negative_comments = [c['text'] for c in sentiment_analysis if c['sentiment'] == 'Negative']
        return self._get_top_keywords(positive_comments), self._get_top_keywords(negative_comments)

    def _get_top_keywords(self, comments: List[str], n: int = 10) -> List[str]:
        all_text = ' '.join(comments).lower()
        words = [w for w in re.findall(r'\w+', all_text) if w not in STOPWORDS]
        if not words:
            return []
        return pd.Series(words).value_counts().head(n).index.tolist()

    def suggest_optimal_publish_time(self) -> str:
        df = self.analyze_upload_patterns()
        if df.empty or 'Hour' not in df.columns:
            return "Insufficient data"
        return f"{df['Hour'].mode()[0]:02d}:00"

    def trending_video_identification(self) -> pd.DataFrame:
        df = self.calculate_performance_metrics()
        if df.empty:
            return pd.DataFrame(columns=['Title', 'Engagement Rate', 'Views'])
        threshold = df['Engagement Rate'].quantile(0.75)
        return df[df['Engagement Rate'] > threshold][['Title', 'Engagement Rate', 'Views']]

    def predict_viral_potential(self) -> pd.DataFrame:
        df = self.video_df.copy()
        df['Title Length'] = df['Title'].apply(lambda x: len(str(x).split()))
        sentiment_analysis = self.analyze_sentiment()
        avg_sentiment = np.mean([c['sentiment_compound'] for c in sentiment_analysis]) if sentiment_analysis else 0
        df['Sentiment Score'] = avg_sentiment
        features = ['Likes', 'Comments', 'Views', 'Title Length', 'Sentiment Score']
        df = df.dropna(subset=features)
        if df.empty:
            return pd.DataFrame(columns=['Title', 'Viral Score'])
        X = StandardScaler().fit_transform(df[features])
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(X, df['Engagement Rate'])
        viral_scores = model.predict(X)
        return pd.DataFrame({'Title': df['Title'], 'Viral Score': viral_scores}).sort_values('Viral Score',
                                                                                             ascending=False)

    def generate_content_ideas(self) -> List[str]:
        pos_keywords, _ = self.content_optimization()
        trending_videos = self.trending_video_identification()
        ideas = [f"Create a video about '{kw}'" for kw in pos_keywords[:3]]
        if not trending_videos.empty:
            ideas.append(f"Expand on '{trending_videos.iloc[0]['Title']}'")
        return ideas

    def analyze_content_mistakes(self) -> List[str]:
        sentiment_analysis = self.analyze_sentiment()
        negative_comments = [c["text"] for c in sentiment_analysis if c["sentiment"] == "Negative"]
        mistakes = []
        if any("too long" in c.lower() for c in negative_comments):
            mistakes.append("Videos might be too lengthy.")
        if any("boring" in c.lower() for c in negative_comments):
            mistakes.append("Content may lack engagement.")
        return mistakes if mistakes else ["No significant mistakes detected."]


# Utility Functions (unchanged)
def format_number(x: float) -> str:
    if x >= 1e9:
        return f"{x / 1e9:.1f}B"
    elif x >= 1e6:
        return f"{x / 1e6:.1f}M"
    elif x >= 1e3:
        return f"{x / 1e3:.1f}K"
    return str(int(x))


# Category-based Top Channels (unchanged)
CATEGORY_CHANNELS = {
    "Travel": ["Travel Vlogs", "Wanderlust", "Globe Trekker"],
    "Study": ["Khan Academy", "CrashCourse", "Study With Me"],
    "Entertainment": ["MrBeast", "PewDiePie", "Dude Perfect"],
    "Business": ["GaryVee", "Entrepreneur", "TEDx Talks"],
    "Song": ["Vevo", "T-Series", "Billboard"],
    "Lifestyle": ["Vogue", "BuzzFeed Nifty", "The Try Guys"],
    "Medical": ["Doctor Mike", "Medlife Crisis", "Osmosis"]
}

# Indian Channels with Top 10 for Each Category (unchanged)
INDIAN_CHANNELS = {
    "Travel": [
        "Tanya Khanijow",
        "Visa2Explore",
        "Mountain Trekker",
        "The Indian Nomad",
        "Travel with RV",
        "Hopscotchers",
        "Desi Explorer",
        "Wanderers Hub",
        "Travel Junkie",
        "Backpacker Panda"
    ],
    "Study": [
        "Unacademy",
        "BYJU'S",
        "Vedantu",
        "Physics Wallah",
        "Khan Academy India",
        "Adda247",
        "Gradeup",
        "Testbook",
        "Toppr",
        "Doubtnut"
    ],
    "Entertainment": [
        "T-Series",
        "Zee Music Company",
        "Sony Music India",
        "Ashish Chanchlani Vines",
        "BB Ki Vines",
        "CarryMinati",
        "Round2Hell",
        "Amit Bhadana",
        "Harsh Beniwal",
        "The Viral Fever (TVF)"
    ],
    "Business": [
        "Think School",
        "Ankur Warikoo",
        "BeerBiceps",
        "Dr. Vivek Bindra",
        "CA Rachana Phadke Ranade",
        "Pranjal Kamra",
        "Asset Yogi",
        "Labour Law Advisor",
        "Pushkar Raj Thakur",
        "Finology Legal"
    ],
    "Song": [
        "T-Series",
        "Zee Music Company",
        "Sony Music India",
        "Tips Music",
        "Saregama Music",
        "Venus Music",
        "Speed Records",
        "Desi Music Factory",
        "Wave Music",
        "Pop Chartbusters"
    ],
    "Lifestyle": [
        "Shruti Arjun Anand",
        "MostlySane",
        "Ashish Chanchlani Vines",
        "Sejal Kumar",
        "Komal Pandey",
        "Mumbiker Nikhil",
        "Flying Beast",
        "Ranjit Kumar",
        "Saili Sawantt",
        "Anaysa"
    ],
    "Medical": [
        "Dr. Vivek Joshi",
        "MedSimplified",
        "Dr. Najeeb Lectures",
        "MediFee Healthcare",
        "Dr. Shweta Singh",
        "Health QnA",
        "Fit Tuber",
        "Dr. Education",
        "Surgery Guru",
        "Dr. Paramjeet Singh"
    ]
}


# Fetch Top Channels by Category (Global) (unchanged)
def get_top_channels_by_category(youtube, category: str) -> pd.DataFrame:
    channel_names = CATEGORY_CHANNELS.get(category, [])
    channel_data = []
    for name in channel_names:
        channel_id = get_channel_id(youtube, name)
        if channel_id:
            stats = get_channel_stats(youtube, channel_id)
            if stats:
                channel_data.append(stats)
            else:
                st.warning(f"Could not fetch stats for {name}.")
        else:
            st.warning(f"Could not find channel ID for {name}.")
    if not channel_data:
        st.error(f"No data available for category: {category}")
        return pd.DataFrame(columns=["Channel_name", "Subscribers", "Views", "Total_videos"])
    df = pd.DataFrame(channel_data)
    return df.sort_values("Subscribers", ascending=False).head(10)


# Fetch Top Indian Channels by Category (unchanged)
def get_top_indian_channels_by_category(youtube, category: str) -> pd.DataFrame:
    channel_names = INDIAN_CHANNELS.get(category, [])
    channel_data = []
    for name in channel_names:
        channel_id = get_channel_id(youtube, name)
        if channel_id:
            stats = get_channel_stats(youtube, channel_id)
            if stats:
                channel_data.append(stats)
            else:
                st.warning(f"Could not fetch stats for {name}.")
        else:
            st.warning(f"Could not find channel ID for {name}.")
    if not channel_data:
        st.error(f"No data available for Indian channels in category: {category}")
        return pd.DataFrame(columns=["Channel_name", "Subscribers", "Views", "Total_videos"])
    df = pd.DataFrame(channel_data)
    return df.sort_values("Subscribers", ascending=False).head(10)


# Define Trending Topics Categories and Search Queries for Influencers (unchanged)
TRENDING_CATEGORIES = {
    "Current News": "breaking news today",
    "Gaming Topics": "gaming news 2025",
    "Social Awareness": "social awareness 2025"
}


# Fetch Trending Topics by Category for Influencers (unchanged)
def get_trending_topics_by_category(youtube, category_query: str) -> List[Dict]:
    global DAILY_QUOTA_LIMIT, QUOTA_COST_SEARCH
    if st.session_state.quota_used + QUOTA_COST_SEARCH > DAILY_QUOTA_LIMIT:
        st.error(
            f"Cannot fetch trending topics: Quota limit of {DAILY_QUOTA_LIMIT} units exceeded. Current usage: {st.session_state.quota_used} units.")
        return []
    try:
        request = youtube.search().list(
            part="snippet",
            q=category_query,
            type="video",
            order="viewCount",
            maxResults=5,
            publishedAfter=(datetime.now() - timedelta(days=7)).isoformat() + "Z"
        )
        response = request.execute()
        st.session_state.quota_used += QUOTA_COST_SEARCH
        trending_videos = []
        for item in response.get("items", []):
            video_id = item["id"]["videoId"]
            video_request = youtube.videos().list(part="statistics", id=video_id)
            video_response = video_request.execute()
            views = int(video_response["items"][0]["statistics"].get("viewCount", 0))
            trending_videos.append({
                "title": item["snippet"]["title"],
                "channel": item["snippet"]["channelTitle"],
                "views": views
            })
        return trending_videos
    except HttpError as e:
        st.error(f"Error fetching trending topics: {str(e)}")
        if e.resp.status == 403 and "quotaExceeded" in str(e):
            st.session_state.quota_used = DAILY_QUOTA_LIMIT
        return []


# Generate Content Idea Suggestions Based on Trending Videos (unchanged)
def generate_content_idea(video_title: str, category: str) -> str:
    if "Current News" in category:
        return f"Create a reaction video or analysis of this news event: '{video_title}'"
    elif "Gaming Topics" in category:
        return f"Create a gameplay video or review inspired by this gaming topic: '{video_title}'"
    elif "Social Awareness" in category:
        return f"Raise awareness by creating a video on this social issue: '{video_title}'"
    return f"Create a video inspired by: '{video_title}'"


# Influencer Functions (unchanged)
def ai_chatbot(query: str) -> str:
    if "content ideas" in query.lower():
        return "Try creating a series on trending topics or collaborate with other creators."
    elif "improve engagement" in query.lower():
        return "Use eye-catching thumbnails, ask questions in videos, and post at optimal times."
    else:
        return "I’m here to help! Ask me about content ideas or engagement strategies."


# New Function to Save All Video Data
def save_all_video_data(youtube, channel_data: pd.DataFrame, output_file: str = "youtube_videos_dataset.csv") -> None:
    all_videos = []
    total_channels = len(channel_data)
    for idx, channel in channel_data.iterrows():
        st.write(f"Fetching videos for {channel['Channel_name']} ({idx + 1}/{total_channels})...")
        video_ids = get_video_ids(youtube, channel["playlist_id"])
        if video_ids:
            video_details = fetch_video_details(youtube, video_ids)
            for video in video_details:
                video["Channel_name"] = channel["Channel_name"]
            all_videos.extend(video_details)
        time.sleep(1)  # Avoid hitting API rate limits

    if all_videos:
        all_videos_df = pd.DataFrame(all_videos)
        all_videos_df = calculate_video_performance_metrics(all_videos_df)
        all_videos_df = analyze_upload_patterns(all_videos_df)
        all_videos_df.to_csv(output_file, index=False)
        st.success(f"Saved {len(all_videos_df)} video records to {output_file}")
        st.write(all_videos_df.head())
    else:
        st.error("No video data was fetched. Check API quota or channel playlist IDs.")


# Main App Logic
def main():
    st.title("YouTube Channel Analytics Dashboard")

    # Initialize session state
    if 'api_key_history' not in st.session_state:
        st.session_state.api_key_history = load_api_key_history()
    if 'current_api_key' not in st.session_state:
        st.session_state.current_api_key = ""
    if 'channel_history' not in st.session_state:
        st.session_state.channel_history = load_channel_history()
    if 'current_channel_names' not in st.session_state:
        st.session_state.current_channel_names = ""

    # Sidebar
    with st.sidebar:
        st.header("API Key Management")
        api_key = st.text_input("YouTube API Key", value=st.session_state.current_api_key, type="password",
                                help="Get from Google Cloud Console", key="api_key_input")
        if api_key and api_key != st.session_state.current_api_key:
            st.session_state.current_api_key = api_key
            if api_key not in [entry["key"] for entry in st.session_state.api_key_history]:
                st.session_state.api_key_history.append({
                    "key": api_key,
                    "timestamp": datetime.now().isoformat()
                })
                save_api_key_history(st.session_state.api_key_history)
            st.success("API key updated successfully.")

        st.subheader("API Key History")
        if st.session_state.api_key_history:
            history_df = pd.DataFrame(st.session_state.api_key_history)
            history_df["API Key"] = [f"****{entry['key'][-4:]}" for entry in st.session_state.api_key_history]
            st.dataframe(history_df[["API Key", "timestamp"]], use_container_width=True)
            for idx, entry in enumerate(st.session_state.api_key_history):
                col1, col2, col3 = st.columns([1, 1, 1])
                with col1:
                    if st.button("Reuse", key=f"reuse_key_{idx}"):
                        st.session_state.current_api_key = entry["key"]
                        st.rerun()
                with col2:
                    st.write("")
                with col3:
                    if st.button("Remove", key=f"remove_key_{idx}"):
                        st.session_state.api_key_history.pop(idx)
                        save_api_key_history(st.session_state.api_key_history)
                        st.rerun()

        st.header("Channel Management")
        channel_names_input = st.text_area("Channel Names (comma-separated)",
                                           value=st.session_state.current_channel_names,
                                           help="E.g., MrBeast, PewDiePie")
        if channel_names_input and channel_names_input != st.session_state.current_channel_names:
            st.session_state.current_channel_names = channel_names_input
            channel_list = [name.strip() for name in channel_names_input.split(",") if name.strip()]
            if channel_list and channel_list not in st.session_state.channel_history:
                st.session_state.channel_history.append(channel_list)
                save_channel_history(st.session_state.channel_history)

        st.subheader("Channel History")
        if st.session_state.channel_history:
            for idx, channels in enumerate(st.session_state.channel_history):
                channel_str = ", ".join(channels)
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.write(f"{idx + 1}. {channel_str}")
                with col2:
                    if st.button("Load", key=f"load_channel_{idx}"):
                        st.session_state.current_channel_names = channel_str
                        st.rerun()
                with col3:
                    if st.button("Remove", key=f"remove_channel_{idx}"):
                        st.session_state.channel_history.pop(idx)
                        save_channel_history(st.session_state.channel_history)
                        st.rerun()

        department = st.selectbox("Department", ["Analytics", "Normal User", "Influencer"])
        if department == "Analytics":
            page = st.radio("Feature",
                            ["Channel Stats", "Video Analysis", "Shorts Analysis", "Sentiment Analysis", "AI Insights",
                             "Channel Comparison", "Subscriber Growth"])
        elif department == "Normal User":
            page = "Top Channels by Category"
        else:
            page = "Influencer Tools"

    youtube = build_youtube_client(st.session_state.current_api_key) if st.session_state.current_api_key else None
    if not youtube:
        st.warning("Please enter a valid API key.")
        return

    # Analytics Department
    if department == "Analytics":
        if page == "Channel Stats":
            channel_names = st.session_state.current_channel_names
            if st.button("Fetch Channel Stats"):
                with st.spinner("Fetching data..."):
                    channel_data_list = []
                    for name in channel_names.split(","):
                        channel_id = get_channel_id(youtube, name.strip())
                        if channel_id:
                            stats = get_channel_stats(youtube, channel_id)
                            if stats:
                                channel_data_list.append(stats)
                    if channel_data_list:
                        st.session_state.channel_data = pd.DataFrame(channel_data_list)
                        st.dataframe(st.session_state.channel_data.style.format(
                            {"Subscribers": format_number, "Views": format_number, "Total_videos": format_number}))

            if "channel_data" in st.session_state and not st.session_state.channel_data.empty:
                for stat in ["Subscribers", "Views", "Total_videos"]:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    sns.barplot(x="Channel_name", y=stat, data=st.session_state.channel_data, ax=ax, hue="Channel_name",
                                legend=False, palette="viridis")
                    ax.set_title(f"{stat} Count", fontsize=16, color="#e0e7ff")
                    ax.set_xlabel("Channel Name", fontsize=12, color="#e0e7ff")
                    ax.set_ylabel(stat, fontsize=12, color="#e0e7ff")
                    ax.tick_params(colors="#e0e7ff")
                    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
                    plt.xticks(rotation=45)
                    st.pyplot(fig)

        elif page == "Video Analysis":
            if "channel_data" in st.session_state:
                for channel in st.session_state.channel_data.itertuples():
                    if st.button(f"Analyze Videos for {channel.Channel_name}"):
                        with st.spinner("Fetching data..."):
                            video_ids = get_video_ids(youtube, channel.playlist_id)
                            video_details = fetch_video_details(youtube, video_ids[:50])
                            video_df = pd.DataFrame(video_details)
                            metrics_df = calculate_video_performance_metrics(video_df)
                            metrics_df = analyze_upload_patterns(metrics_df)
                            st.session_state[f"video_data_{channel.Channel_name}"] = metrics_df
                            st.dataframe(metrics_df[["Title", "Views", "Likes", "Comments", "Engagement Rate"]])
                            display_performance_metrics(metrics_df)
                            display_monthly_metrics(metrics_df)

                # New button to save all video data
                if st.button("Save All Video Data to CSV"):
                    with st.spinner("Fetching and saving all video data..."):
                        if "channel_data" in st.session_state and not st.session_state.channel_data.empty:
                            save_all_video_data(youtube, st.session_state.channel_data)
                        else:
                            st.error("No channel data available to save. Please fetch channel stats first.")

        elif page == "Shorts Analysis":
            video_data_keys = [k for k in st.session_state if k.startswith("video_data_")]
            if video_data_keys:
                channel_name = st.selectbox("Select Channel", [k.split("_")[-1] for k in video_data_keys])
                video_df = st.session_state[f"video_data_{channel_name}"]
                shorts_df = get_shorts_analysis(video_df)
                popular_videos_df = get_popular_videos(video_df)
                live_videos_df = get_popular_live_videos(video_df)
                display_shorts_analysis(shorts_df)
                display_popular_videos(popular_videos_df)
                display_live_videos(live_videos_df)

        elif page == "Sentiment Analysis":
            video_data_keys = [k for k in st.session_state if k.startswith("video_data_")]
            if video_data_keys:
                channel_name = st.selectbox("Select Channel", [k.split("_")[-1] for k in video_data_keys])
                video_df = st.session_state[f"video_data_{channel_name}"]
                video_titles = video_df["Title"].tolist()
                title_to_id = dict(zip(video_df["Title"], video_df["Video_id"]))
                selected_title = st.selectbox("Select Video", video_titles)
                video_id = title_to_id[selected_title]
                if st.button("Analyze Comments"):
                    comments = get_video_comments(youtube, video_id)
                    display_sentiment_analysis(comments)

        elif page == "AI Insights":
            video_data_keys = [k for k in st.session_state if k.startswith("video_data_")]
            if video_data_keys:
                channel_name = st.selectbox("Select Channel", [k.split("_")[-1] for k in video_data_keys])
                video_df = st.session_state[f"video_data_{channel_name}"]
                assistant = YouTubeAnalyticsAssistant(video_df,
                                                      get_video_comments(youtube, video_df["Video_id"].iloc[0]))
                st.write("Optimal Publish Time:", assistant.suggest_optimal_publish_time())
                st.write("Viral Potential:")
                st.dataframe(assistant.predict_viral_potential())
                st.write("Content Ideas:", assistant.generate_content_ideas())
                wordcloud = assistant.create_wordcloud()
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation="bilinear")
                ax.axis("off")
                ax.set_title("Title Word Cloud", fontsize=16, color="#e0e7ff")
                st.pyplot(fig)

        elif page == "Channel Comparison":
            video_data_keys = [k for k in st.session_state if k.startswith("video_data_")]
            if video_data_keys:
                video_dfs = {k.split("_")[-1]: st.session_state[k] for k in video_data_keys}
                compare_channels(video_dfs)

        elif page == "Subscriber Growth":
            if "channel_data" in st.session_state and not st.session_state.channel_data.empty:
                years = st.slider("Select years of history", 1, 5, 2)
                display_subscriber_growth(st.session_state.channel_data, years)

    # Normal User Department
    elif department == "Normal User":
        st.subheader("Top Channels by Category")
        category = st.selectbox("Select Category", list(CATEGORY_CHANNELS.keys()))
        region = st.radio("Select Region", ["Global", "India"])

        st.write(f"Current API Quota Usage: {st.session_state.quota_used}/{DAILY_QUOTA_LIMIT} units")

        if st.button("Show Top Channels"):
            num_channels = len(INDIAN_CHANNELS.get(category, [])) if region == "India" else len(
                CATEGORY_CHANNELS.get(category, []))
            required_quota = num_channels * QUOTA_COST_SEARCH
            if st.session_state.quota_used + required_quota > DAILY_QUOTA_LIMIT:
                st.error(
                    f"Insufficient quota to fetch data for {num_channels} channels. Required: {required_quota} units. Available: {DAILY_QUOTA_LIMIT - st.session_state.quota_used} units. Please wait until the quota resets at midnight PDT or use a different API key.")
            else:
                if region == "India":
                    top_channels = get_top_indian_channels_by_category(youtube, category)
                    st.subheader(f"Top Indian {category} Channels")
                else:
                    top_channels = get_top_channels_by_category(youtube, category)
                    st.subheader(f"Top Global {category} Channels")

                st.dataframe(top_channels[["Channel_name", "Subscribers", "Views", "Total_videos"]].style.format(
                    {"Subscribers": format_number, "Views": format_number, "Total_videos": format_number}))

                if not top_channels.empty:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    sns.barplot(x="Channel_name", y="Subscribers", data=top_channels, ax=ax, hue="Channel_name",
                                legend=False, palette="plasma")
                    ax.set_title(f"Top 10 {region} {category} Channels by Subscribers", fontsize=16, color="#e0e7ff")
                    ax.set_xlabel("Channel Name", fontsize=12, color="#e0e7ff")
                    ax.set_ylabel("Subscribers", fontsize=12, color="#e0e7ff")
                    ax.tick_params(colors="#e0e7ff")
                    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: format_number(x)))
                    plt.xticks(rotation=45)
                    st.pyplot(fig)

    # Influencer Department
    elif department == "Influencer":
        st.subheader("Influencer Tools")
        tab1, tab2, tab3 = st.tabs(["Trending Topics", "Content Mistakes", "AI Chatbot"])

        with tab1:
            st.write("### Trending Topics for Content Ideas")
            st.write(f"Current API Quota Usage: {st.session_state.quota_used}/{DAILY_QUOTA_LIMIT} units")
            category = st.selectbox("Select Trending Category", list(TRENDING_CATEGORIES.keys()))
            if st.button("Fetch Trending Topics"):
                required_quota = QUOTA_COST_SEARCH
                if st.session_state.quota_used + required_quota > DAILY_QUOTA_LIMIT:
                    st.error(
                        f"Insufficient quota to fetch trending topics. Required: {required_quota} units. Available: {DAILY_QUOTA_LIMIT - st.session_state.quota_used} units. Please wait until the quota resets at midnight PDT or use a different API key.")
                else:
                    trending_videos = get_trending_topics_by_category(youtube, TRENDING_CATEGORIES[category])
                    if trending_videos:
                        st.write(f"#### Top 5 Trending Videos in {category}")
                        for idx, video in enumerate(trending_videos, 1):
                            st.write(
                                f"**{idx}. {video['title']}** by {video['channel']} ({format_number(video['views'])} views)")
                            st.write(f"- **Content Idea**: {generate_content_idea(video['title'], category)}")
                    else:
                        st.write("No trending videos found for this category.")

        with tab2:
            video_data_keys = [k for k in st.session_state if k.startswith("video_data_")]
            if video_data_keys:
                channel_name = st.selectbox("Select Channel", [k.split("_")[-1] for k in video_data_keys])
                video_df = st.session_state[f"video_data_{channel_name}"]
                assistant = YouTubeAnalyticsAssistant(video_df,
                                                      get_video_comments(youtube, video_df["Video_id"].iloc[0]))
                mistakes = assistant.analyze_content_mistakes()
                st.write("Potential Mistakes:")
                for mistake in mistakes:
                    st.write(f"- {mistake}")

        with tab3:
            query = st.text_input("Ask the AI Chatbot")
            if query:
                response = ai_chatbot(query)
                st.write("AI Response:", response)


if __name__ == "__main__":
    main()