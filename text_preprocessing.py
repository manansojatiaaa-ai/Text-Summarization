import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
import re
import string

def download_nltk_resources():
    """Download required NLTK resources if not already downloaded."""
    resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'punkt_tab']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except:
            pass

download_nltk_resources()

class TextPreprocessor:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text):
        """Remove special characters, URLs, and extra whitespace."""
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\@\w+|\#', '', text)
        text = text.strip()
        return text
    
    def tokenize_sentences(self, text):
        """Split text into sentences."""
        return sent_tokenize(text)
    
    def tokenize_words(self, text):
        """Split text into words."""
        return word_tokenize(text.lower())
    
    def remove_stopwords(self, words):
        """Remove stopwords from list of words."""
        return [word for word in words if word not in self.stop_words and word not in string.punctuation]
    
    def stem_words(self, words):
        """Apply stemming to words."""
        return [self.stemmer.stem(word) for word in words]
    
    def lemmatize_words(self, words):
        """Apply lemmatization to words."""
        return [self.lemmatizer.lemmatize(word) for word in words]
    
    def preprocess(self, text, remove_stopwords=True, stem=False, lemmatize=True):
        """Complete preprocessing pipeline."""
        text = self.clean_text(text)
        words = self.tokenize_words(text)
        
        if remove_stopwords:
            words = self.remove_stopwords(words)
        
        if stem:
            words = self.stem_words(words)
        elif lemmatize:
            words = self.lemmatize_words(words)
        
        return words
    
    def get_word_frequency(self, words):
        """Calculate word frequency dictionary."""
        freq_dict = {}
        for word in words:
            freq_dict[word] = freq_dict.get(word, 0) + 1
        return freq_dict
