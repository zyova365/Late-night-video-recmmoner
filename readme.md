# 🎬 Mood-Based YouTube Channel Recommender

Ever sit down to eat and can't decide what to watch on YouTube?  
**Zyova** built an AI that solves that exact problem.

This project uses **machine learning (Scikit-learn)** to recommend YouTube channels based on how you're feeling. Just type your mood, and the AI suggests a channel that fits your vibe — trained on real YouTube channel descriptions.

---

## 🚀 Features

- 🧠 Text-based input: describe your mood or what you feel like watching
- 🤖 ML model trained on 900+ YouTube channel descriptions
- 🔗 Returns a link to a YouTube channel that matches your vibe
- 📦 Uses Naive Bayes + TF-IDF from Scikit-learn

---

## 🧰 Tech Stack

- Python 3
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Naive Bayes classifier

---

## 📂 Dataset

This project uses [YouTube Channels dataset](https://www.kaggle.com/datasets/zhitaochen/channels) from Kaggle, which includes:
- Channel ID
- Channel URL
- Channel Description

---

## 🔧 How to Run

1. **Clone this repo**
   ```bash
   git clone https://github.com/yourusername/yt-mood-recommender.git
   cd yt-mood-recommender
