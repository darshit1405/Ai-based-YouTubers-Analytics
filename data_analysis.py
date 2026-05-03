import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import warnings

# Ensure stopwords are downloaded with error handling
def setup_nltk_resources():
    try:
        nltk.download('stopwords', quiet=True)
        return set(stopwords.words('english'))
    except Exception as e:
        warnings.warn(f"Failed to download NLTK stopwords: {e}")
        return set()

STOPWORDS = setup_nltk_resources()

# Initialize Sentiment Analyzer with error handling
def setup_sentiment_analyzer():
    try:
        return SentimentIntensityAnalyzer()
    except Exception as e:
        warnings.warn(f"Failed to initialize Sentiment Analyzer: {e}")
        return None

SENTIMENT_ANALYZER = setup_sentiment_analyzer()

# Data Analysis Functions
def calculate_video_performance_metrics(video_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate performance metrics (Like Rate, Comment Rate, Engagement Rate) for videos.
    """
    df = video_df.copy()
    if "Views" not in df.columns or "Likes" not in df.columns or "Comments" not in df.columns:
        warnings.warn("Required columns ('Views', 'Likes', 'Comments') not found in DataFrame.")
        return df
    df["Views"] = pd.to_numeric(df["Views"], errors='coerce').fillna(1)  # Handle NaN and zero views
    df["Likes"] = pd.to_numeric(df["Likes"], errors='coerce').fillna(0)
    df["Comments"] = pd.to_numeric(df["Comments"], errors='coerce').fillna(0)
    if df["Views"].eq(0).any():
        warnings.warn("Found zero 'Views' values, replacing with 1 to avoid division by zero.")
        df.loc[df["Views"] == 0, "Views"] = 1
    df["Like Rate"] = (df["Likes"] / df["Views"] * 100).round(2)
    df["Comment Rate"] = (df["Comments"] / df["Views"] * 100).round(2)
    df["Engagement Rate"] = ((df["Likes"] + df["Comments"]) / df["Views"] * 100).round(2)
    return df

def analyze_upload_patterns(video_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze upload patterns by extracting hour and month of publication.
    """
    df = video_df.copy()
    if "Published At" not in df.columns:
        warnings.warn("Column 'Published At' not found in DataFrame.")
        return df
    df["Published At"] = pd.to_datetime(df["Published At"], errors='coerce')
    df["Hour"] = df["Published At"].dt.hour
    df["Month"] = df["Published At"].dt.to_period("M")
    return df

def create_title_wordcloud(video_df: pd.DataFrame) -> WordCloud:
    """
    Generate a word cloud from video titles.
    """
    if video_df.empty or "Title" not in video_df.columns:
        warnings.warn("DataFrame is empty or 'Title' column is missing.")
        return WordCloud(width=800, height=400).generate("")
    text = " ".join(video_df["Title"].astype(str))
    return WordCloud(width=800, height=400).generate(text)

def get_shorts_analysis(video_df: pd.DataFrame) -> pd.DataFrame:
    """
    Get top 10 YouTube Shorts by likes.
    """
    if "Is_Short" not in video_df.columns:
        warnings.warn("Column 'Is_Short' not found in DataFrame.")
        return pd.DataFrame()
    return video_df[video_df["Is_Short"]].sort_values("Likes", ascending=False).head(10)

def get_popular_videos(video_df: pd.DataFrame) -> pd.DataFrame:
    """
    Get top 10 popular non-Short, non-Live videos by likes.
    """
    if "Is_Short" not in video_df.columns or "Is_Live" not in video_df.columns:
        warnings.warn("Columns 'Is_Short' or 'Is_Live' not found in DataFrame.")
        return pd.DataFrame()
    return video_df[~video_df["Is_Short"] & ~video_df["Is_Live"]].sort_values("Likes", ascending=False).head(10)

def get_popular_live_videos(video_df: pd.DataFrame) -> pd.DataFrame:
    """
    Get top 10 live videos by likes.
    """
    if "Is_Live" not in video_df.columns:
        warnings.warn("Column 'Is_Live' not found in DataFrame.")
        return pd.DataFrame()
    return video_df[video_df["Is_Live"]].sort_values("Likes", ascending=False).head(10)

# YouTubeAnalyticsAssistant Class
class YouTubeAnalyticsAssistant:
    def __init__(self, video_df: pd.DataFrame, comments: List[Dict[str, str]]):
        """
        Initialize the YouTube Analytics Assistant.
        """
        self.video_df = video_df.copy()
        if "Published At" in self.video_df.columns:
            self.video_df["Published At"] = pd.to_datetime(self.video_df["Published At"], errors='coerce')
        self.comments = comments if comments else []
        self.analyzer = SENTIMENT_ANALYZER if SENTIMENT_ANALYZER else None

    def analyze_sentiment(self) -> List[Dict[str, str]]:
        """
        Analyze sentiment of comments using VaderSentiment.
        """
        if not self.comments or not self.analyzer:
            warnings.warn("No comments available or Sentiment Analyzer not initialized.")
            return []
        analyzed_comments = []
        for comment in self.comments:
            text = comment.get("text", "")
            if text:
                sentiment_scores = self.analyzer.polarity_scores(text)
                compound = sentiment_scores["compound"]
                sentiment = "Positive" if compound >= 0.05 else "Negative" if compound <= -0.05 else "Neutral"
                analyzed_comments.append({"text": text, "sentiment": sentiment, "sentiment_compound": compound})
        return analyzed_comments

    def calculate_performance_metrics(self) -> pd.DataFrame:
        """
        Calculate video performance metrics.
        """
        return calculate_video_performance_metrics(self.video_df)

    def analyze_upload_patterns(self) -> pd.DataFrame:
        """
        Analyze upload patterns.
        """
        return analyze_upload_patterns(self.video_df)

    def create_wordcloud(self) -> WordCloud:
        """
        Create a word cloud from video titles.
        """
        return create_title_wordcloud(self.video_df)

    def predict_video_performance(self) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Predict video performance using a Random Forest Regressor.
        """
        df = self.video_df.copy()
        if "Published At" in df.columns:
            df["Days Since Published"] = (datetime.now() - df["Published At"]).dt.days
        features = ["Likes", "Comments", "Days Since Published"]
        if "Engagement Rate" in df.columns:
            features.append("Engagement Rate")
        target = "Views"
        df = df.dropna(subset=features + [target])
        if df.empty:
            warnings.warn("Insufficient data for performance prediction.")
            return pd.DataFrame(), {"mse": float("inf"), "r2": -float("inf")}
        X, y = df[features], df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        return pd.DataFrame({"Actual Views": y_test, "Predicted Views": y_pred}), {
            "mse": mean_squared_error(y_test, y_pred), "r2": r2_score(y_test, y_pred)}

    def suggest_optimal_publish_time(self) -> str:
        """
        Suggest the optimal publish time based on engagement rate or mode of upload hours.
        """
        df = self.analyze_upload_patterns()
        if df.empty or "Hour" not in df.columns:
            warnings.warn("Insufficient data for optimal publish time suggestion.")
            return "Insufficient data"
        if "Engagement Rate" in self.video_df.columns:
            merged_df = df.merge(self.video_df[["Video_id", "Engagement Rate"]], on="Video_id", how="left")
            optimal_hour = merged_df.groupby("Hour")["Engagement Rate"].mean().idxmax()
        else:
            optimal_hour = df["Hour"].mode()[0] if not df["Hour"].isna().all() else 0
        return f"{optimal_hour:02d}:00"

    def predict_viral_potential(self) -> pd.DataFrame:
        """
        Predict the viral potential of videos using a Random Forest Regressor.
        """
        df = self.video_df.copy()
        df["Title Length"] = df["Title"].apply(lambda x: len(str(x).split()))
        sentiment_analysis = self.analyze_sentiment()
        avg_sentiment = np.mean([c["sentiment_compound"] for c in sentiment_analysis]) if sentiment_analysis else 0
        df["Sentiment Score"] = avg_sentiment
        features = ["Likes", "Comments", "Views", "Title Length", "Sentiment Score"]
        df = df.dropna(subset=features)
        if df.empty or "Engagement Rate" not in df.columns:
            warnings.warn("Insufficient data for viral potential prediction.")
            return pd.DataFrame(columns=["Title", "Viral Score"])
        X = StandardScaler().fit_transform(df[features])
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(X, df["Engagement Rate"])
        viral_scores = model.predict(X)
        return pd.DataFrame({"Title": df["Title"], "Viral Score": viral_scores}).sort_values("Viral Score", ascending=False)

    def trending_video_identification(self) -> pd.DataFrame:
        """
        Identify trending videos based on engagement rate threshold.
        """
        df = self.calculate_performance_metrics()
        if df.empty or "Engagement Rate" not in df.columns:
            warnings.warn("Insufficient data for trending video identification.")
            return pd.DataFrame(columns=["Title", "Engagement Rate", "Views"])
        threshold = df["Engagement Rate"].quantile(0.75)
        return df[df["Engagement Rate"] > threshold][["Title", "Engagement Rate", "Views"]]

    def content_optimization(self) -> Tuple[List[str], List[str]]:
        """
        Optimize content by extracting top positive and negative keywords from comments.
        """
        sentiment_analysis = self.analyze_sentiment()
        positive_comments = [c["text"] for c in sentiment_analysis if c["sentiment"] == "Positive"]
        negative_comments = [c["text"] for c in sentiment_analysis if c["sentiment"] == "Negative"]
        return self._get_top_keywords(positive_comments), self._get_top_keywords(negative_comments)

    def _get_top_keywords(self, comments: List[str], n: int = 10) -> List[str]:
        """
        Extract top keywords from comments excluding stopwords.
        """
        all_text = " ".join(comments).lower()
        words = [w for w in re.findall(r"\w+", all_text) if w not in STOPWORDS]
        if not words:
            return []
        return pd.Series(words).value_counts().head(n).index.tolist()

    def generate_content_ideas(self) -> List[str]:
        """
        Generate content ideas based on positive keywords and trending videos.
        """
        pos_keywords, _ = self.content_optimization()
        trending_videos = self.trending_video_identification()
        ideas = [f"Create a video about '{kw}'" for kw in pos_keywords[:3]]
        if not trending_videos.empty:
            ideas.append(f"Expand on '{trending_videos.iloc[0]['Title']}'")
        return ideas if ideas else ["No content ideas generated due to insufficient data."]

    def analyze_content_mistakes(self) -> List[str]:
        """
        Analyze potential content mistakes based on negative comments.
        """
        sentiment_analysis = self.analyze_sentiment()
        negative_comments = [c["text"] for c in sentiment_analysis if c["sentiment"] == "Negative"]
        mistakes = []
        if any("too long" in c.lower() for c in negative_comments):
            mistakes.append("Videos might be too lengthy.")
        if any("boring" in c.lower() for c in negative_comments):
            mistakes.append("Content may lack engagement.")
        return mistakes if mistakes else ["No significant mistakes detected."]

if __name__ == "__main__":
    # Sample data with current date (April 03, 2025) and new fields
    current_date = datetime(2025, 4, 3, 1, 33)  # Current date and time (01:33 AM PDT)
    video_df = pd.DataFrame({
        "Video_id": ["v1", "v2", "v3", "v4"],
        "Title": ["Python Tutorial 2025", "AI Basics Short", "Data Science Intro", "Live Q&A Session"],
        "Views": [10000, 5000, 20000, 15000],
        "Likes": [500, 200, 1000, 750],
        "Comments": [50, 20, 100, 80],
        "Published At": [
            current_date - timedelta(days=35),
            current_date - timedelta(days=20),
            current_date - timedelta(days=50),
            current_date - timedelta(days=10)
        ],
        "Duration": [300, 45, 600, 3600],  # in seconds
        "Is_Short": [False, True, False, False],
        "Is_Live": [False, False, False, True]
    })
    comments = [
        {"text": "Great video in 2025!"},
        {"text": "Too slow and too long"},
        {"text": "Loved the AI content"},
        {"text": "Nice explanation"},
        {"text": "Boring content this year"}
    ]
    assistant = YouTubeAnalyticsAssistant(video_df, comments)

    # Test new and existing functionalities
    print("Sentiment Analysis:", assistant.analyze_sentiment())
    performance_df, metrics = assistant.predict_video_performance()
    print("Performance Prediction:", performance_df, "Metrics:", metrics)
    print("Optimal Publish Time:", assistant.suggest_optimal_publish_time())
    print("Viral Potential:", assistant.predict_viral_potential())
    print("Trending Videos:", assistant.trending_video_identification())
    print("Content Ideas:", assistant.generate_content_ideas())
    print("Shorts Analysis:", get_shorts_analysis(video_df))
    print("Popular Videos:", get_popular_videos(video_df))
    print("Live Videos:", get_popular_live_videos(video_df))
    print("Content Mistakes:", assistant.analyze_content_mistakes())