# ================================
# Import Required Libraries
# ================================

import re
import nltk
from nltk.corpus import stopwords

# Download stopwords from NLTK (only needed once)
nltk.download('stopwords')

# Load English stopwords (common words like "the", "is", "and", etc.)
stop_words = set(stopwords.words('english'))

# List of common spam-related words/phrases
spam_words = [
    'win', 'prize', 'congratulations', 'click here', 'limited offer', 'offer',
    'free', 'urgent', 'scam', 'spam', 'click this', 'click this link','lottery'
    'fake bank', 'buy now'
]

# ================================
# Preprocessing Function
# ================================

def preprocess_text(text):
    """
    Cleans and prepares input text for model prediction.
    Steps:
    - Removes URLs and numbers
    - Converts text to lowercase
    - Highlights spam keywords by replacing spaces with underscores
    - Removes stopwords (e.g., "is", "the", "and")
    """

    # Handle non-string inputs safely
    if not isinstance(text, str):
        return ''
    
    # Replace URLs with the word 'URL'
    text = re.sub(r'http\S+|www\S+|https\S+', 'URL', text, flags=re.MULTILINE)

    # Replace numbers with the word 'NUMBER'
    text = re.sub(r'\d+', 'NUMBER', text)

    # Convert to lowercase and remove leading/trailing spaces
    text = text.lower().strip()

    # Replace spam-related phrases with underscore versions (e.g. "click here" → "click_here")
    for word in spam_words:
        text = text.replace(word, word.replace(" ", "_"))

    # Split into words and remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]

    # Return cleaned sentence
    return ' '.join(words)
