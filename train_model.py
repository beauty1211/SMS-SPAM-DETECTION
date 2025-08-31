# ================================
# Import Required Libraries
# ================================

import pandas as pd
import re
import joblib
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample
from preprocess import preprocess_text  # Custom function for text cleaning

# ================================
# Load and Prepare the Dataset
# ================================

# Read the CSV file and select only the required columns
df = pd.read_csv("spam.csv", encoding='latin-1')[['v1', 'v2']]

# Rename columns to make them simple
df.columns = ['label', 'message']  # 'v1' becomes 'label', 'v2' becomes 'message'

# Convert text labels to numbers: ham = 0, spam = 1
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Apply text preprocessing to each message
df['message'] = df['message'].apply(preprocess_text)

# ================================
# Balance the Dataset
# ================================

# Separate spam and ham messages
spam_df = df[df['label'] == 1]  # All spam messages
ham_df = df[df['label'] == 0]   # All ham (non-spam) messages

# Upsample spam messages to match ham count (90% of ham count)
spam_upsampled = resample(spam_df,
                          replace=True,                      # Allow duplicates
                          n_samples=int(len(ham_df) * 0.9),  # Target count
                          random_state=42)                   # Fixed randomness

# Combine ham and upsampled spam into one balanced dataset
df = pd.concat([ham_df, spam_upsampled])

# Shuffle the dataset randomly
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Show the number of ham and spam messages
print("Class distribution:")
print(df['label'].value_counts())

# ================================
# Split the Dataset
# ================================

# Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42
)

# ================================
# Create Machine Learning Pipeline
# ================================

# Build a pipeline that:
# 1. Converts text to TF-IDF features (including bigrams)
# 2. Trains a Logistic Regression model

model = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),  # bigrams help in context
    ('clf', LogisticRegression(class_weight='balanced', max_iter=1000))
])

# ================================
# Train and Evaluate the Model
# ================================

# Train the model using training data
model.fit(X_train, y_train)

# Predict on the test data
y_pred = model.predict(X_test)

# Show the model's accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# ================================
# Save the Trained Model
# ================================

# Save the model to a file (used later in UI)
joblib.dump(model, 'spam_model.pkl')
