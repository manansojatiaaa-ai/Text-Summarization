import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from text_preprocessing import TextPreprocessor
import nltk

class TextSummarizer:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
    
    def calculate_sentence_scores(self, sentences, word_frequencies):
        """Calculate importance score for each sentence based on word frequencies."""
        sentence_scores = {}
        
        for i, sentence in enumerate(sentences):
            words = self.preprocessor.tokenize_words(sentence)
            words = self.preprocessor.remove_stopwords(words)
            
            if len(words) > 0:
                score = sum(word_frequencies.get(word, 0) for word in words) / len(words)
                sentence_scores[i] = score
        
        return sentence_scores
    
    def tfidf_summarize(self, text, num_sentences=3):
        """Summarize text using TF-IDF based sentence scoring."""
        sentences = self.preprocessor.tokenize_sentences(text)
        
        if len(sentences) <= num_sentences:
            return text
        
        words = self.preprocessor.preprocess(text, remove_stopwords=True, lemmatize=True)
        word_frequencies = self.preprocessor.get_word_frequency(words)
        
        max_freq = max(word_frequencies.values()) if word_frequencies else 1
        for word in word_frequencies:
            word_frequencies[word] = word_frequencies[word] / max_freq
        
        sentence_scores = self.calculate_sentence_scores(sentences, word_frequencies)
        
        sorted_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)
        top_sentence_indices = sorted([idx for idx, score in sorted_sentences[:num_sentences]])
        
        summary = ' '.join([sentences[i] for i in top_sentence_indices])
        return summary
    
    def get_summary_by_ratio(self, text, ratio=0.3):
        """Summarize text by keeping a ratio of original sentences."""
        sentences = self.preprocessor.tokenize_sentences(text)
        num_sentences = max(1, int(len(sentences) * ratio))
        return self.tfidf_summarize(text, num_sentences)
    
    def get_summary_by_length(self, text, length='medium'):
        """Summarize text based on predefined length categories."""
        sentences = self.preprocessor.tokenize_sentences(text)
        total_sentences = len(sentences)
        
        if length == 'short':
            num_sentences = max(1, min(3, total_sentences // 4))
        elif length == 'medium':
            num_sentences = max(2, min(5, total_sentences // 3))
        else:  # long
            num_sentences = max(3, min(8, total_sentences // 2))
        
        return self.tfidf_summarize(text, num_sentences)
