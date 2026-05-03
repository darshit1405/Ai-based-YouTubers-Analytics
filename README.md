# YouTube Analytics Dashboard
A powerful, interactive web application built with Streamlit to analyze YouTube channel performance, video metrics, and comment sentiment using the YouTube Data API. Designed for Analytics Teams, Normal Users, and Influencers, this dashboard provides insights through visualizations, AI-driven predictions, and content optimization recommendations.
Table of Contents

Features
Technologies Used
Setup and Installation
How to Run
Project Importance
Professional-Level Requirements
Contributing
License

Features
Analytics Teams

Channel Statistics: View subscriber counts, total views, and video counts with bar charts.
Video Analysis: Analyze video performance metrics (views, likes, engagement rates) over time.
Shorts and Live Analysis: Identify top-performing YouTube Shorts and live videos.
Sentiment Analysis: Analyze comment sentiment (positive, neutral, negative) using VADER.
AI Insights: Predict video performance, suggest optimal publish times, and generate content ideas using machine learning.
Channel Comparison: Compare engagement rates across multiple channels.
Subscriber Growth: Visualize simulated subscriber growth over time.
Data Export: Save all video data to a CSV file for further analysis.

Normal Users

Top Channels: Explore top 10 channels by category (e.g., Travel, Entertainment) globally or in India.

Influencers

Trending Topics: Discover trending videos and generate content ideas.
Content Mistakes: Identify issues in videos based on negative comments.
AI Chatbot: Get simple advice on content creation and engagement strategies.

Technologies Used
The project leverages the following Python libraries and tools:



Tool/Library
Purpose



Streamlit
Builds the interactive web-based dashboard.


Pandas
Data manipulation and storage for channel and video data.


Matplotlib & Seaborn
Generate visualizations (bar charts, line plots, pie charts).


Scikit-learn
Machine learning for predicting video performance (RandomForestRegressor).


NLTK
Text preprocessing (stopwords) for sentiment analysis and keyword extraction.


VADER Sentiment
Rule-based sentiment analysis for YouTube comments.


Google API Client
Connects to the YouTube Data API for fetching channel and video data.


WordCloud
Creates word clouds from video titles for content insights.


JSON & OS
Manage persistent storage for API keys, channel history, and caches.


Setup and Installation
Prerequisites

Python 3.8+: Ensure Python is installed (python --version).
YouTube Data API Key: Obtain from the Google Cloud Console.
Git: For cloning the repository.

Installation Steps

Clone the Repository:
git clone https://github.com/your-username/youtube-analytics-dashboard.git
cd youtube-analytics-dashboard


Create a Virtual Environment (recommended):
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install Dependencies:
pip install -r requirements.txt

requirements.txt (create if not included):
streamlit==1.24.0
pandas==2.0.3
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
nltk==3.8.1
vaderSentiment==3.3.2
google-api-python-client==2.93.0
wordcloud==1.9.2


Download NLTK Data:Run the following in a Python shell:
import nltk
nltk.download('stopwords')


Obtain YouTube API Key:

Create a project in the Google Cloud Console.
Enable the YouTube Data API v3.
Generate an API key and keep it secure.



How to Run

Launch the Streamlit App:
streamlit run app.py

Replace app.py with the name of your main Python file.

Access the Dashboard:

Open your browser at http://localhost:8501.
Enter your YouTube API key in the sidebar.
Input channel names (e.g., "MrBeast, PewDiePie") and select a department (Analytics, Normal User, Influencer).


Explore Features:

Use the sidebar to manage API keys and channel history.
Navigate department-specific pages to analyze data or discover trends.



Project Importance
This project is significant for the following reasons:

Data-Driven Decision Making:

Empowers content creators and businesses to optimize strategies based on engagement metrics and sentiment analysis.
Helps users discover popular channels and trending topics.


Versatile Use Cases:

Supports analytics teams (deep insights), normal users (content discovery), and influencers (content creation).
Includes region-specific analysis (global and India).


Efficient Resource Use:

Implements caching and API quota tracking to respect the YouTube API’s 10,000-unit daily limit.
Persists data (API keys, channel history) for seamless user experience.


Educational Value:

Demonstrates integration of APIs, data analysis, machine learning, and visualization.
Showcases Python best practices and UI design with Streamlit.


Scalability Potential:

Modular code allows easy addition of features (e.g., new analytics or integrations).



Professional-Level Requirements
To elevate this project to a production-grade application, consider the following enhancements:
Security

Authentication: Implement OAuth 2.0 or user login to secure API keys and data.
Encryption: Encrypt stored API keys in JSON files using libraries like cryptography.

Scalability

Database: Replace JSON files with a database (e.g., PostgreSQL, MongoDB) for robust storage.
Cloud Deployment: Deploy on Streamlit Cloud, Heroku, or AWS with Docker for scalability.
Load Balancing: Handle multiple users with a reverse proxy (e.g., Nginx).

Advanced Analytics

NLP Models: Use transformer-based models (e.g., BERT) for nuanced sentiment analysis.
Topic Modeling: Add LDA to identify comment themes.

Performance

Quota Management: Support multiple API keys with automatic rotation.
Caching: Use Redis for faster data retrieval.

User Experience

Interactive Visuals: Replace Matplotlib with Plotly for dynamic charts.
Accessibility: Ensure WCAG compliance and mobile responsiveness.
Theming: Add light/dark mode toggle.

Reliability

Error Handling: Add comprehensive try-catch blocks and user-friendly error messages.
Logging: Use logging module to track usage and errors.
Monitoring: Integrate Sentry for real-time error tracking.

Testing and Documentation

Unit Tests: Write tests with pytest for API calls and data processing.
Documentation: Use Sphinx or MkDocs for developer guides.
CI/CD: Set up GitHub Actions for automated testing and deployment.

Compliance

Data Privacy: Ensure GDPR/CCPA compliance for comment data.
Privacy Policy: Include if publicly deployed.

Contributing
We welcome contributions! To contribute:

Fork the repository.
Create a feature branch:git checkout -b feature/your-feature


Commit your changes:git commit -m 'Add your feature'


Push to the branch:git push origin feature/your-feature


Open a pull request with a detailed description.

Please adhere to the Code of Conduct and follow PEP 8 style guidelines.
License
This project is licensed under the MIT License. See the LICENSE file for details.
