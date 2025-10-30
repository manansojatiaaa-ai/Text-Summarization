import streamlit as st
import pandas as pd
from text_preprocessing import TextPreprocessor
from text_summarizer import TextSummarizer
from sentiment_analyzer import SentimentAnalyzer
from pdf_extractor import PDFExtractor
from wordcloud_generator import WordCloudGenerator
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="NLP Text Analysis Tool",
    page_icon="📝",
    layout="wide"
)

def initialize_components():
    """Initialize all NLP components."""
    if 'preprocessor' not in st.session_state:
        st.session_state.preprocessor = TextPreprocessor()
    if 'summarizer' not in st.session_state:
        st.session_state.summarizer = TextSummarizer()
    if 'sentiment_analyzer' not in st.session_state:
        st.session_state.sentiment_analyzer = SentimentAnalyzer()
    if 'pdf_extractor' not in st.session_state:
        st.session_state.pdf_extractor = PDFExtractor()
    if 'wordcloud_generator' not in st.session_state:
        st.session_state.wordcloud_generator = WordCloudGenerator()

def main():
    initialize_components()
    
    st.title("📝 NLP Text Analysis & Summarization Tool")
    st.markdown("""
    This application demonstrates various NLP techniques including:
    - **Text Preprocessing**: Tokenization, Stemming, Lemmatization
    - **Text Summarization**: TF-IDF based extractive summarization
    - **Sentiment Analysis**: VADER and TextBlob sentiment scoring
    - **Word Cloud Generation**: Visual representation of word frequencies
    """)
    
    st.sidebar.header("⚙️ Configuration")
    
    input_method = st.sidebar.radio(
        "Choose Input Method:",
        ["Text Input", "PDF Upload"]
    )
    
    text_content = ""
    
    if input_method == "Text Input":
        st.subheader("📄 Enter Your Text")
        text_content = st.text_area(
            "Paste your text here:",
            height=200,
            placeholder="Enter the text you want to analyze and summarize..."
        )
    else:
        st.subheader("📎 Upload PDF Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=['pdf']
        )
        
        if uploaded_file is not None:
            with st.spinner("Extracting text from PDF..."):
                try:
                    text_content = st.session_state.pdf_extractor.extract_text_from_pdf(uploaded_file)
                    st.success(f"Successfully extracted text from PDF!")
                    
                    with st.expander("View Extracted Text"):
                        st.text_area("Extracted Content:", text_content, height=150)
                except Exception as e:
                    st.error(f"Error processing PDF: {str(e)}")
    
    if text_content and len(text_content.strip()) > 0:
        st.sidebar.subheader("Summary Settings")
        summary_length = st.sidebar.select_slider(
            "Summary Length:",
            options=['short', 'medium', 'long'],
            value='medium'
        )
        
        st.sidebar.subheader("Word Cloud Settings")
        wc_colormap = st.sidebar.selectbox(
            "Color Scheme:",
            ['viridis', 'plasma', 'inferno', 'magma', 'Blues', 'Greens', 'Reds', 'Oranges']
        )
        
        wc_background = st.sidebar.selectbox(
            "Background Color:",
            ['white', 'black', 'lightgray']
        )
        
        if st.button("🚀 Analyze Text", type="primary"):
            with st.spinner("Analyzing text..."):
                tab1, tab2, tab3, tab4 = st.tabs([
                    "📊 Summary", 
                    "💭 Sentiment Analysis", 
                    "☁️ Word Cloud", 
                    "📈 Statistics"
                ])
                
                with tab1:
                    st.subheader("Text Summary")
                    summary = st.session_state.summarizer.get_summary_by_length(
                        text_content, 
                        length=summary_length
                    )
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Original Length", f"{len(text_content.split())} words")
                    with col2:
                        st.metric("Summary Length", f"{len(summary.split())} words")
                    
                    st.markdown("### Generated Summary")
                    st.info(summary)
                    
                    sentences = st.session_state.preprocessor.tokenize_sentences(text_content)
                    st.caption(f"Original text had {len(sentences)} sentences. Summary contains {len(st.session_state.preprocessor.tokenize_sentences(summary))} sentences.")
                
                with tab2:
                    st.subheader("Sentiment Analysis Results")
                    
                    sentiment_results = st.session_state.sentiment_analyzer.get_comprehensive_analysis(text_content)
                    
                    st.markdown(f"### Overall Sentiment: **{sentiment_results['overall_sentiment']}**")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### VADER Sentiment Analysis")
                        vader = sentiment_results['vader']
                        st.metric("Sentiment", vader['sentiment'])
                        
                        vader_df = pd.DataFrame({
                            'Metric': ['Positive', 'Negative', 'Neutral', 'Compound'],
                            'Score': [
                                vader['positive'], 
                                vader['negative'], 
                                vader['neutral'], 
                                vader['compound']
                            ]
                        })
                        st.dataframe(vader_df, hide_index=True, use_container_width=True)
                        
                        fig, ax = plt.subplots(figsize=(8, 4))
                        scores = [vader['positive'], vader['negative'], vader['neutral']]
                        labels = ['Positive', 'Negative', 'Neutral']
                        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
                        ax.bar(labels, scores, color=colors)
                        ax.set_ylabel('Score')
                        ax.set_title('VADER Sentiment Scores')
                        ax.set_ylim(0, 1)
                        st.pyplot(fig)
                    
                    with col2:
                        st.markdown("#### TextBlob Sentiment Analysis")
                        textblob = sentiment_results['textblob']
                        st.metric("Sentiment", textblob['sentiment'])
                        
                        textblob_df = pd.DataFrame({
                            'Metric': ['Polarity', 'Subjectivity'],
                            'Score': [textblob['polarity'], textblob['subjectivity']]
                        })
                        st.dataframe(textblob_df, hide_index=True, use_container_width=True)
                        
                        st.markdown("**Polarity:** -1 (negative) to +1 (positive)")
                        st.markdown("**Subjectivity:** 0 (objective) to 1 (subjective)")
                        
                        fig, ax = plt.subplots(figsize=(8, 4))
                        metrics = ['Polarity', 'Subjectivity']
                        scores = [textblob['polarity'], textblob['subjectivity']]
                        colors = ['#3498db', '#9b59b6']
                        ax.barh(metrics, scores, color=colors)
                        ax.set_xlabel('Score')
                        ax.set_title('TextBlob Metrics')
                        ax.set_xlim(-1, 1)
                        st.pyplot(fig)
                
                with tab3:
                    st.subheader("Word Cloud Visualization")
                    
                    wordcloud = st.session_state.wordcloud_generator.generate_wordcloud(
                        text_content,
                        background_color=wc_background,
                        colormap=wc_colormap,
                        max_words=100
                    )
                    
                    if wordcloud:
                        fig = st.session_state.wordcloud_generator.plot_wordcloud(wordcloud)
                        st.pyplot(fig)
                    else:
                        st.warning("Not enough content to generate a word cloud.")
                    
                    st.markdown("### Top 20 Most Frequent Words")
                    word_freq = st.session_state.wordcloud_generator.get_word_frequencies(text_content, top_n=20)
                    
                    if word_freq:
                        freq_df = pd.DataFrame(word_freq, columns=['Word', 'Frequency'])
                        
                        col1, col2 = st.columns([2, 1])
                        with col1:
                            fig, ax = plt.subplots(figsize=(10, 6))
                            words = [item[0] for item in word_freq[:15]]
                            freqs = [item[1] for item in word_freq[:15]]
                            ax.barh(words, freqs, color='skyblue')
                            ax.set_xlabel('Frequency')
                            ax.set_title('Top 15 Most Frequent Words')
                            ax.invert_yaxis()
                            st.pyplot(fig)
                        
                        with col2:
                            st.dataframe(freq_df, hide_index=True, use_container_width=True)
                
                with tab4:
                    st.subheader("Text Statistics")
                    
                    words = st.session_state.preprocessor.tokenize_words(text_content)
                    sentences = st.session_state.preprocessor.tokenize_sentences(text_content)
                    processed_words = st.session_state.preprocessor.preprocess(text_content)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Characters", len(text_content))
                    with col2:
                        st.metric("Total Words", len(words))
                    with col3:
                        st.metric("Total Sentences", len(sentences))
                    with col4:
                        st.metric("Unique Words", len(set(processed_words)))
                    
                    avg_word_length = sum(len(word) for word in words) / len(words) if words else 0
                    avg_sentence_length = len(words) / len(sentences) if sentences else 0
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Avg Word Length", f"{avg_word_length:.2f} chars")
                    with col2:
                        st.metric("Avg Sentence Length", f"{avg_sentence_length:.2f} words")
                    with col3:
                        lexical_diversity = len(set(processed_words)) / len(processed_words) if processed_words else 0
                        st.metric("Lexical Diversity", f"{lexical_diversity:.2%}")
                    
                    st.markdown("### Text Preprocessing Results")
                    
                    with st.expander("View Preprocessing Details"):
                        preprocessed_text = ' '.join(processed_words[:100])
                        st.markdown("**First 100 Preprocessed Words (lemmatized, stopwords removed):**")
                        st.text(preprocessed_text)
    
    else:
        st.info("👆 Please enter text or upload a PDF file to begin analysis.")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### About This Tool
    
    This NLP application demonstrates:
    - **Tokenization**: Breaking text into sentences and words
    - **Lemmatization**: Converting words to base forms
    - **TF-IDF**: Term Frequency-Inverse Document Frequency
    - **Sentiment Analysis**: Emotional tone detection
    - **Word Cloud**: Visual word frequency representation
    
    Built with Python, NLTK, spaCy, scikit-learn, and Streamlit.
    """)

if __name__ == "__main__":
    main()
