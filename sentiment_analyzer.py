from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

class SentimentAnalyzer:
    def __init__(self):
        self.vader_analyzer = SentimentIntensityAnalyzer()
    
    def analyze_vader(self, text):
        """Analyze sentiment using VADER (Valence Aware Dictionary and sEntiment Reasoner)."""
        scores = self.vader_analyzer.polarity_scores(text)
        
        if scores['compound'] >= 0.05:
            sentiment = 'Positive'
        elif scores['compound'] <= -0.05:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
        
        return {
            'sentiment': sentiment,
            'positive': scores['pos'],
            'negative': scores['neg'],
            'neutral': scores['neu'],
            'compound': scores['compound']
        }
    
    def analyze_textblob(self, text):
        """Analyze sentiment using TextBlob."""
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        if polarity > 0.1:
            sentiment = 'Positive'
        elif polarity < -0.1:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
        
        return {
            'sentiment': sentiment,
            'polarity': polarity,
            'subjectivity': subjectivity
        }
    
    def get_comprehensive_analysis(self, text):
        """Get sentiment analysis from both VADER and TextBlob."""
        vader_result = self.analyze_vader(text)
        textblob_result = self.analyze_textblob(text)
        
        combined = {
            'vader': vader_result,
            'textblob': textblob_result
        }
        
        vader_compound = vader_result['compound']
        textblob_polarity = textblob_result['polarity']
        
        avg_score = (vader_compound + textblob_polarity) / 2
        
        if avg_score > 0.1:
            overall_sentiment = 'Positive'
        elif avg_score < -0.1:
            overall_sentiment = 'Negative'
        else:
            overall_sentiment = 'Neutral'
        
        combined['overall_sentiment'] = overall_sentiment
        combined['overall_score'] = avg_score
        
        return combined
