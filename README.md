# 🎬 Movie Review Sentiment Analysis

## 📌 Project Overview
This project focuses on **Natural Language Processing (NLP)** and binary classification to automatically detect human sentiment (Positive or Negative) from raw textual movie reviews. By analyzing a massive corpus of text, this machine learning pipeline transforms unstructured linguistic data into actionable insights, providing a scalable solution for audience reception analysis.

## 📊 Dataset
The model is trained and evaluated on a subset of the benchmark **IMDb Movie Review Dataset**.
* **Total Samples:** 25,309 Reviews
* **Class Distribution:** Perfectly balanced (50% Positive / 50% Negative)
* **Data Split:** 80% Training (20,247 samples) / 20% Testing (5,062 samples)

## ⚙️ Methodology & Pipeline

### 1. Text Preprocessing
Raw textual data is heavily unstructured. The NLTK library was used to clean the data:
* **Lowercasing & Tokenization**
* **Noise Removal:** Stripping HTML tags (`<br />`), punctuation, and special characters.
* **Stopword Removal:** Eliminating common, low-value English words to focus on sentiment-heavy adjectives.

### 2. Feature Extraction
Transformed text into mathematical vectors with a capped feature space of 10,000 dimensions:
* **Bag of Words (BoW):** Baseline frequency mapping.
* **TF-IDF (Term Frequency-Inverse Document Frequency):** Primary vectorization technique used to penalize frequent uninformative words and boost rare, highly polar terms.

### 3. Machine Learning Algorithms
Four distinct classification models were benchmarked:
1. **Multinomial Naïve Bayes**
2. **Logistic Regression**
3. **Linear Support Vector Machine (SVM)**
4. **Custom Hybrid Model:** An engineered ensemble combining the probabilistic confidence of Logistic Regression with the structural classification boundaries of an SVM.

## 🏆 Experimental Results

The models were rigorously evaluated against unseen testing data. **Logistic Regression** and the **Hybrid Model** emerged as the top performers. 

| Algorithm | Feature Extraction | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Naïve Bayes | BoW | 84.67% | 0.85 | 0.85 | 0.85 |
| Naïve Bayes | TF-IDF | 86.59% | 0.87 | 0.87 | 0.87 |
| Linear SVM | TF-IDF | 88.34% | 0.88 | 0.88 | 0.88 |
| **Logistic Regression** | **TF-IDF** | **88.96%** | **0.89** | **0.89** | **0.89** |
| **Hybrid (LR + SVM)** | **TF-IDF** | **88.82%** | **0.89** | **0.89** | **0.89** |

*Note: The Hybrid model achieved a rigorous Matthews Correlation Coefficient (MCC) of **0.7764** and an exceptionally low False Discovery Rate of **0.1155**, indicating a highly balanced and reliable classification system free of majority-class bias.*


