import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt_tab')
# 1. Load the list of common words (stop words)
stop_words = set(stopwords.words('english'))

def clean_text(text):
    # 1. Lowercase the text
    text = text.lower()

    # 2. Remove punctuation and special characters
    # This keeps only letters and numbers
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    # 3. Tokenization (split text into individual words)
    tokens = word_tokenize(text)

    # 4. Remove Stop Words (words like 'a', 'the', 'is')
    filtered_tokens = [word for word in tokens if word not in stop_words]

    # 5. Rejoin the filtered words back into a single string
    return " ".join(filtered_tokens)