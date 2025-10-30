from wordcloud import WordCloud
import matplotlib.pyplot as plt
from text_preprocessing import TextPreprocessor
import io

class WordCloudGenerator:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
    
    def generate_wordcloud(self, text, width=800, height=400, background_color='white', 
                          colormap='viridis', max_words=100):
        """Generate a word cloud from text."""
        words = self.preprocessor.preprocess(text, remove_stopwords=True, lemmatize=True)
        processed_text = ' '.join(words)
        
        if not processed_text.strip():
            return None
        
        wordcloud = WordCloud(
            width=width,
            height=height,
            background_color=background_color,
            colormap=colormap,
            max_words=max_words,
            relative_scaling=0.5,
            min_font_size=10
        ).generate(processed_text)
        
        return wordcloud
    
    def plot_wordcloud(self, wordcloud):
        """Create a matplotlib figure for the word cloud."""
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        plt.tight_layout(pad=0)
        return fig
    
    def get_word_frequencies(self, text, top_n=20):
        """Get top N word frequencies from text."""
        words = self.preprocessor.preprocess(text, remove_stopwords=True, lemmatize=True)
        word_freq = self.preprocessor.get_word_frequency(words)
        
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return sorted_words[:top_n]
