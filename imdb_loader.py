
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import re
import string
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("IMDB Dataset.csv")

# Display first 5 rows
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Dataset information
print("\nDataset Information:")
df.info()

# Sentiment distribution
print("\nSentiment Distribution:")
print(df['sentiment'].value_counts())

# Display 3 reviews
for i in range(3):
    print(f"\nReview {i + 1}:")
    print(df['review'][i])
    print("-" * 80)

# Review length histogram
review_lengths = df['review'].apply(len)

plt.figure(figsize=(10, 5))
plt.hist(review_lengths, bins=50)
plt.title("Distribution of IMDB Review Lengths")
plt.xlabel("Number of Characters")
plt.ylabel("Number of Reviews")
plt.show()


def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove HTML break tags
    text = re.sub(r'<br\s*/?>', ' ', text)

    # Remove other HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove extra spaces
    text = ' '.join(text.split())

    return text
# Test cleaning on 3 reviews

for i in range(3):

    original = df['review'].iloc[i]

    cleaned = clean_text(original)

    print(f"\nOriginal Review {i + 1}:")
    print(original[:300])

    print("\nCleaned Review:")
    print(cleaned[:300])

    print("-" * 80)


# Convert sentiment labels into numbers

df['sentiment'] = df['sentiment'].map({
    'positive': 1,
    'negative': 0
})

print("\nConverted Sentiment Labels:")
print(df['sentiment'].value_counts())


# Apply text cleaning to all reviews

df['cleaned_review'] = df['review'].apply(clean_text)

print("\nCleaned Dataset:")
print(df[['cleaned_review', 'sentiment']].head())



# Separate input and output

X = df['cleaned_review']
y = df['sentiment']

# Split into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Display dataset sizes

print("\nTraining and Testing Data:")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)



# Create CountVectorizer

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2)
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("Training Shape:", X_train_vectorized.shape)
print("Testing Shape:", X_test_vectorized.shape)

# Display dimensions
print("\nVectorized Data:")
print("Training:", X_train_vectorized.shape)
print("Testing:", X_test_vectorized.shape)

# Display first 20 vocabulary words

print("\nFirst 20 Vocabulary Words:")
print(vectorizer.get_feature_names_out()[:20])

print("\nTotal Vocabulary Size:")
print(len(vectorizer.vocabulary_))


# Create Logistic Regression model

model = LogisticRegression(max_iter=1000)

# Train the model
print("\nTraining the model...")

model.fit(X_train_vectorized, y_train)

print("Model training completed!")


from sklearn.metrics import accuracy_score

# Predict test dataset
y_pred = model.predict(X_test_vectorized)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")


# Function to predict sentiment

def predict_sentiment(text):

    # Clean the input text
    cleaned = clean_text(text)

    # Convert text into numerical features
    vectorized = vectorizer.transform([cleaned])

    # Predict sentiment
    prediction = model.predict(vectorized)[0]

    # Convert numerical prediction into text
    if prediction == 1:
        return "Positive"
    else:
        return "Negative"


# Test custom movie reviews

test_reviews = [
    "This movie was absolutely fantastic and amazing!",
    "The worst movie I have ever watched.",
    "The acting was brilliant and the story was beautiful.",
    "Terrible screenplay and boring characters.",
    "The movie was not bad at all."
]

print("\nCustom Review Predictions:")

for review in test_reviews:
    result = predict_sentiment(review)

    print("\nReview:", review)
    print("Prediction:", result)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("IMDB Sentiment Analysis - Confusion Matrix")
plt.show()

from sklearn.metrics import classification_report

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"]
))


from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vectorized, y_train)

print("Model training completed!")

print(predict_sentiment("The movie was not bad at all."))

import joblib

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")