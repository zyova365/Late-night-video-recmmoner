# 1. Imports
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
import joblib

#Load and clean your dataset
df = pd.read_csv("channels.csv")
df = df.dropna(subset=["id", "description"])  # Drop rows with missing info

#Vectorize the descriptions
vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
X = vectorizer.fit_transform(df["description"])

#Encode channel IDs as labels
encoder = LabelEncoder()
y = encoder.fit_transform(df["id"])

#Train a Naive Bayes model
model = MultinomialNB()
model.fit(X, y)

#joblib.dump(filename='model.joblip')
#function to recommend a YouTuber based on mood

def recommend_youtuber(user_input):
    x_input = vectorizer.transform([user_input])
    pred = model.predict(x_input)
    channel_id = encoder.inverse_transform(pred)[0]
    # Get the full YouTube URL for display
    url = df[df['id'] == channel_id]['url'].values[0]
    return f"You should watch: {url}"

# 7. CLI loop to try it out
print("🤖 YouTube Mood Recommender is ready!")
while True:
    mood = input("\nDescribe what you're feeling (or type 'exit'): ")
    if mood.lower() in ["exit", "quit"]:
        break
    result = recommend_youtuber(mood)
    print(result)
