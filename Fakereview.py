import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import re
from textblob import TextBlob
import base64
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Fake Review Detector AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    
    .fake-review {
        background: linear-gradient(90deg, #ff9a9e 0%, #fecfef 100%);
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ff6b6b;
        margin: 0.5rem 0;
    }
    
    .real-review {
        background: linear-gradient(90deg, #a8edea 0%, #fed6e3 100%);
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #51cf66;
        margin: 0.5rem 0;
    }
    
    .upload-section {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        border: 2px dashed #dee2e6;
        text-align: center;
        margin: 1rem 0;
    }
    
    .analytics-container {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    .confidence-high { color: #51cf66; font-weight: bold; }
    .confidence-medium { color: #ffd43b; font-weight: bold; }
    .confidence-low { color: #ff6b6b; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


class AdvancedFakeReviewDetector:
    def __init__(self):
        self.spam_keywords = [
            'click here', 'buy now', 'limited offer', 'act now', 'call now',
            'free money', 'risk free', 'satisfaction guaranteed', 'no obligation',
            'winner', 'congratulations', 'selected', 'claim your', 'cash bonus'
        ]
        
        self.fake_patterns = [
            r'\b(amazing|awesome|perfect|excellent|fantastic|incredible|outstanding){3,}',
            r'([!]{3,})',
            r'([A-Z]{5,})',
            r'(www\.|http|\.com|\.org)',
            r'(\$\d+)',
            r'(call\s*\d{3}[-.\s]?\d{3}[-.\s]?\d{4})',
        ]
        
        self.common_stopwords = set([
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'been', 'be',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these',
            'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which',
            'who', 'when', 'where', 'why', 'how', 'all', 'each', 'every', 'both',
            'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
            'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just'
        ])
    
    def calculate_text_statistics(self, text):
        if not text or len(text.strip()) == 0:
            return {
                'word_count': 0, 'char_count': 0, 'avg_word_length': 0,
                'sentence_count': 0, 'exclamation_count': 0, 'question_count': 0,
                'caps_ratio': 0, 'digit_count': 0, 'special_char_count': 0,
                'stopword_ratio': 0, 'unique_word_ratio': 0
            }
        
        words = text.split()
        word_count = len(words)
        char_count = len(text)
        
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        sentence_count = max(len(sentences), 1)
        
        avg_word_length = np.mean([len(w) for w in words]) if words else 0
        
        exclamation_count = text.count('!')
        question_count = text.count('?')
        
        caps_count = sum(1 for c in text if c.isupper())
        caps_ratio = caps_count / len(text) if text else 0
        
        digit_count = sum(1 for c in text if c.isdigit())
        
        special_chars = sum(1 for c in text if not c.isalnum() and not c.isspace())
        
        words_lower = [w.lower() for w in words]
        stopword_count = sum(1 for w in words_lower if w in self.common_stopwords)
        stopword_ratio = stopword_count / word_count if word_count > 0 else 0
        
        unique_words = len(set(words_lower))
        unique_word_ratio = unique_words / word_count if word_count > 0 else 0
        
        return {
            'word_count': word_count,
            'char_count': char_count,
            'avg_word_length': avg_word_length,
            'sentence_count': sentence_count,
            'exclamation_count': exclamation_count,
            'question_count': question_count,
            'caps_ratio': caps_ratio,
            'digit_count': digit_count,
            'special_char_count': special_chars,
            'stopword_ratio': stopword_ratio,
            'unique_word_ratio': unique_word_ratio
        }
    
    def calculate_sentiment(self, text):
        try:
            blob = TextBlob(text)
            return {
                'polarity': blob.sentiment.polarity,
                'subjectivity': blob.sentiment.subjectivity
            }
        except:
            return {'polarity': 0.0, 'subjectivity': 0.0}
    
    def detect_spam_keywords(self, text):
        text_lower = text.lower()
        spam_count = sum(1 for keyword in self.spam_keywords if keyword in text_lower)
        return spam_count
    
    def detect_fake_patterns(self, text):
        pattern_count = 0
        for pattern in self.fake_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                pattern_count += 1
        return pattern_count
    
    def calculate_repetition_score(self, text):
        words = text.lower().split()
        if len(words) < 2:
            return 0.0
        
        word_freq = {}
        for word in words:
            if len(word) > 3:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        max_freq = max(word_freq.values()) if word_freq else 1
        repetition_score = (max_freq - 1) / len(words) if len(words) > 0 else 0
        
        return min(repetition_score * 10, 1.0)
    
    def calculate_rating_consistency(self, text, rating):
        sentiment = self.calculate_sentiment(text)
        polarity = sentiment['polarity']
        
        expected_polarity = (rating - 3) / 2
        
        consistency_score = 1 - abs(polarity - expected_polarity)
        
        return max(0, consistency_score)
    
    def detect_sentiment_rating_mismatch(self, text, rating):
        sentiment = self.calculate_sentiment(text)
        polarity = sentiment['polarity']
        
        is_positive_text = polarity > 0.3
        is_negative_text = polarity < -0.3
        is_neutral_text = -0.3 <= polarity <= 0.3
        
        is_low_rating = rating <= 2
        is_high_rating = rating >= 4
        is_mid_rating = rating == 3
        
        mismatch_score = 0.0
        mismatch_type = None
        
        if is_positive_text and is_low_rating:
            mismatch_score = abs(polarity) * 0.5
            mismatch_type = "positive_text_low_rating"
        
        elif is_negative_text and is_high_rating:
            mismatch_score = abs(polarity) * 0.5
            mismatch_type = "negative_text_high_rating"
        
        elif is_neutral_text and (is_low_rating or is_high_rating):
            mismatch_score = 0.2
            mismatch_type = "neutral_text_extreme_rating"
        
        positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 
                         'perfect', 'awesome', 'love', 'best', 'outstanding', 'superb']
        negative_words = ['bad', 'terrible', 'horrible', 'awful', 'worst', 'poor', 'disappointing',
                         'useless', 'waste', 'never', 'hate', 'disgusting', 'pathetic']
        
        text_lower = text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        if positive_count > negative_count and is_low_rating:
            keyword_mismatch = min((positive_count - negative_count) * 0.15, 0.4)
            mismatch_score = max(mismatch_score, keyword_mismatch)
            if mismatch_type is None:
                mismatch_type = "positive_keywords_low_rating"
        
        elif negative_count > positive_count and is_high_rating:
            keyword_mismatch = min((negative_count - positive_count) * 0.15, 0.4)
            mismatch_score = max(mismatch_score, keyword_mismatch)
            if mismatch_type is None:
                mismatch_type = "negative_keywords_high_rating"
        
        return mismatch_score, mismatch_type
    
    def detect_fake_review(self, text, rating=5):
        stats = self.calculate_text_statistics(text)
        sentiment = self.calculate_sentiment(text)
        spam_count = self.detect_spam_keywords(text)
        pattern_count = self.detect_fake_patterns(text)
        repetition = self.calculate_repetition_score(text)
        rating_consistency = self.calculate_rating_consistency(text, rating)
        mismatch_score, mismatch_type = self.detect_sentiment_rating_mismatch(text, rating)
        
        fake_score = 0.0
        weights = {}
        
        if stats['word_count'] < 10:
            fake_score += 0.15
            weights['too_short'] = 0.15
        elif stats['word_count'] > 500:
            fake_score += 0.10
            weights['too_long'] = 0.10
        
        if stats['exclamation_count'] > 3:
            fake_score += min(stats['exclamation_count'] * 0.05, 0.20)
            weights['excessive_exclamation'] = min(stats['exclamation_count'] * 0.05, 0.20)
        
        if stats['caps_ratio'] > 0.3:
            fake_score += 0.15
            weights['excessive_caps'] = 0.15
        
        if abs(sentiment['polarity']) > 0.8:
            fake_score += 0.10
            weights['extreme_sentiment'] = 0.10
        
        if sentiment['subjectivity'] > 0.8:
            fake_score += 0.08
            weights['high_subjectivity'] = 0.08
        
        if spam_count > 0:
            fake_score += min(spam_count * 0.15, 0.30)
            weights['spam_keywords'] = min(spam_count * 0.15, 0.30)
        
        if pattern_count > 0:
            fake_score += min(pattern_count * 0.10, 0.25)
            weights['suspicious_patterns'] = min(pattern_count * 0.10, 0.25)
        
        fake_score += repetition * 0.20
        if repetition > 0:
            weights['repetition'] = repetition * 0.20
        
        if stats['unique_word_ratio'] < 0.3:
            fake_score += 0.10
            weights['low_vocabulary'] = 0.10
        
        if rating_consistency < 0.3:
            fake_score += 0.15
            weights['rating_inconsistency'] = 0.15
        
        if mismatch_score > 0:
            fake_score += mismatch_score
            if mismatch_type == "positive_text_low_rating":
                weights['positive_text_but_low_rating'] = mismatch_score
            elif mismatch_type == "negative_text_high_rating":
                weights['negative_text_but_high_rating'] = mismatch_score
            elif mismatch_type == "positive_keywords_low_rating":
                weights['positive_words_but_low_rating'] = mismatch_score
            elif mismatch_type == "negative_keywords_high_rating":
                weights['negative_words_but_high_rating'] = mismatch_score
            elif mismatch_type == "neutral_text_extreme_rating":
                weights['neutral_text_extreme_rating'] = mismatch_score
        
        if stats['digit_count'] > 5:
            fake_score += 0.08
            weights['excessive_digits'] = 0.08
        
        fake_probability = min(fake_score, 1.0)
        
        features = {
            **stats,
            **sentiment,
            'spam_count': spam_count,
            'pattern_count': pattern_count,
            'repetition_score': repetition,
            'rating_consistency': rating_consistency,
            'sentiment_rating_mismatch': mismatch_score,
            'mismatch_type': mismatch_type if mismatch_type else 'none',
            'fake_probability': fake_probability,
            'weights': weights
        }
        
        return fake_probability, features
    
    def analyze_reviews(self, reviews_df):
        results = []
        
        for idx, row in reviews_df.iterrows():
            review_text = str(row.get('review_text', row.get('text', row.get('Review', ''))))
            rating = float(row.get('rating', row.get('Rating', 5)))
            
            fake_prob, features = self.detect_fake_review(review_text, rating)
            
            is_fake = 1 if fake_prob > 0.5 else 0
            confidence = fake_prob if is_fake else (1 - fake_prob)
            
            result = {
                'review_text': review_text,
                'rating': rating,
                'is_fake': is_fake,
                'fake_probability': fake_prob,
                'confidence': confidence,
                'prediction': 'FAKE' if is_fake else 'REAL',
                **features
            }
            
            results.append(result)
        
        return pd.DataFrame(results)


def create_download_link(df, filename, link_text):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}" style="background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); color: white; padding: 10px 20px; text-decoration: none; border-radius: 25px; font-weight: bold; display: inline-block; margin: 5px;">{link_text}</a>'
    return href


def main():
    st.markdown("""
        <div class="main-header">
            <h1>🔍 Fake Review Detector AI</h1>
            <p>Advanced AI-powered system to identify authentic vs. fake reviews</p>
        </div>
    """, unsafe_allow_html=True)
    
    if 'detector' not in st.session_state:
        st.session_state.detector = AdvancedFakeReviewDetector()
    
    with st.sidebar:
        st.markdown("## 🎛️ Control Panel")
        
        st.markdown("### ⚙️ Detection Settings")
        confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
        show_probabilities = st.checkbox("Show Prediction Probabilities", True)
        show_analytics = st.checkbox("Show Advanced Analytics", True)
        show_features = st.checkbox("Show Detection Features", False)
        
        st.markdown("---")
        st.success("🟢 Model Ready")
        st.info("Using rule-based ML detection system")
        
        st.markdown("---")
        st.markdown("### 📊 Detection Criteria")
        st.markdown("""
        - Text length analysis
        - Sentiment consistency
        - **Sentiment-rating mismatch**
        - **Positive text + low rating**
        - **Negative text + high rating**
        - Spam keyword detection
        - Pattern recognition
        - Repetition analysis
        - Vocabulary diversity
        - Writing style analysis
        """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("## 📝 Input Reviews")
        
        input_method = st.radio(
            "Choose Input Method:",
            ["Manual Input", "Upload CSV", "Upload Excel", "Upload JSON"],
            horizontal=True
        )
        
        reviews_df = None
        
        if input_method == "Manual Input":
            st.markdown('<div class="upload-section">', unsafe_allow_html=True)
            
            with st.form("manual_review_form"):
                review_text = st.text_area(
                    "Review Text", 
                    height=150,
                    placeholder="Enter the review text here..."
                )
                
                col_rating, col_helpful = st.columns(2)
                with col_rating:
                    rating = st.selectbox("Rating", [1, 2, 3, 4, 5], index=4)
                with col_helpful:
                    helpful_votes = st.number_input("Helpful Votes", min_value=0, value=0)
                
                submitted = st.form_submit_button("🔍 Analyze Review", use_container_width=True)
                
                if submitted and review_text.strip():
                    reviews_df = pd.DataFrame({
                        'review_text': [review_text],
                        'rating': [rating],
                        'helpful_votes': [helpful_votes]
                    })
            
            st.markdown('</div>', unsafe_allow_html=True)
            
        elif input_method == "Upload CSV":
            uploaded_file = st.file_uploader(
                "Upload CSV file", 
                type=['csv'],
                help="CSV should contain columns: review_text, rating (optional), helpful_votes (optional)"
            )
            
            if uploaded_file:
                try:
                    reviews_df = pd.read_csv(uploaded_file)
                    st.success(f"✅ Loaded {len(reviews_df)} reviews")
                    st.dataframe(reviews_df.head(), use_container_width=True)
                except Exception as e:
                    st.error(f"Error reading CSV: {str(e)}")
        
        elif input_method == "Upload Excel":
            uploaded_file = st.file_uploader(
                "Upload Excel file", 
                type=['xlsx', 'xls'],
                help="Excel should contain columns: review_text, rating (optional), helpful_votes (optional)"
            )
            
            if uploaded_file:
                try:
                    reviews_df = pd.read_excel(uploaded_file)
                    st.success(f"✅ Loaded {len(reviews_df)} reviews")
                    st.dataframe(reviews_df.head(), use_container_width=True)
                except Exception as e:
                    st.error(f"Error reading Excel: {str(e)}")
        
        elif input_method == "Upload JSON":
            uploaded_file = st.file_uploader(
                "Upload JSON file", 
                type=['json'],
                help="JSON should be an array of objects with review_text field"
            )
            
            if uploaded_file:
                try:
                    json_data = json.load(uploaded_file)
                    reviews_df = pd.DataFrame(json_data)
                    st.success(f"✅ Loaded {len(reviews_df)} reviews")
                    st.dataframe(reviews_df.head(), use_container_width=True)
                except Exception as e:
                    st.error(f"Error reading JSON: {str(e)}")
    
    with col2:
        st.markdown("## 🎯 Analysis Results")
        
        if reviews_df is not None:
            with st.spinner("Analyzing reviews..."):
                results_df = st.session_state.detector.analyze_reviews(reviews_df)
                
                total_reviews = len(results_df)
                fake_count = int(results_df['is_fake'].sum())
                real_count = total_reviews - fake_count
                fake_percentage = (fake_count / total_reviews) * 100
                
                st.markdown('<div class="analytics-container">', unsafe_allow_html=True)
                
                col_metrics1, col_metrics2, col_metrics3 = st.columns(3)
                
                with col_metrics1:
                    st.metric(
                        "Total Reviews", 
                        total_reviews,
                        help="Total number of reviews analyzed"
                    )
                
                with col_metrics2:
                    st.metric(
                        "Fake Reviews", 
                        fake_count,
                        delta=f"{fake_percentage:.1f}%",
                        delta_color="inverse",
                        help="Number and percentage of detected fake reviews"
                    )
                
                with col_metrics3:
                    st.metric(
                        "Real Reviews", 
                        real_count,
                        delta=f"{100-fake_percentage:.1f}%",
                        help="Number and percentage of authentic reviews"
                    )
                
                st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("👆 Upload or enter reviews to analyze")
    
    if 'results_df' in locals():
        st.markdown("## 📊 Detailed Results")
        
        tab1, tab2, tab3, tab4 = st.tabs(["📋 All Reviews", "❌ Fake Reviews", "✅ Real Reviews", "📈 Analytics"])
        
        with tab1:
            for idx, row in results_df.iterrows():
                prediction_class = "fake-review" if row['is_fake'] == 1 else "real-review"
                confidence_class = (
                    "confidence-high" if row['confidence'] > 0.8 else 
                    "confidence-medium" if row['confidence'] > 0.6 else 
                    "confidence-low"
                )
                
                st.markdown(f'<div class="{prediction_class}">', unsafe_allow_html=True)
                st.markdown(f"**{row['prediction']}** - Confidence: <span class='{confidence_class}'>{row['confidence']:.1%}</span>")
                
                if show_probabilities:
                    st.markdown(f"*Fake Probability: {row['fake_probability']:.3f}*")
                
                review_text = str(row['review_text'])
                st.write(f"📝 {review_text[:200]}{'...' if len(review_text) > 200 else ''}")
                
                st.write(f"⭐ Rating: {row['rating']}")
                
                if show_features and row['is_fake'] == 1:
                    weights = row.get('weights', {})
                    if weights:
                        st.markdown("**Detection Factors:**")
                        for factor, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True):
                            factor_name = factor.replace('_', ' ').title()
                            st.write(f"  • {factor_name}: {weight:.2f}")
                
                st.markdown('</div>', unsafe_allow_html=True)
        
        with tab2:
            fake_reviews = results_df[results_df['is_fake'] == 1]
            st.markdown(f"### Found {len(fake_reviews)} Fake Reviews")
            
            if len(fake_reviews) > 0:
                for idx, row in fake_reviews.iterrows():
                    st.markdown('<div class="fake-review">', unsafe_allow_html=True)
                    st.markdown(f"**Confidence: {row['confidence']:.1%}**")
                    st.write(f"📝 {row['review_text']}")
                    st.write(f"⭐ Rating: {row['rating']}")
                    
                    if show_features:
                        weights = row.get('weights', {})
                        if weights:
                            st.markdown("**Why flagged as fake:**")
                            for factor, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True)[:3]:
                                factor_name = factor.replace('_', ' ').title()
                                st.write(f"  • {factor_name}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown(
                    create_download_link(fake_reviews, "fake_reviews.csv", "📥 Download Fake Reviews"),
                    unsafe_allow_html=True
                )
            else:
                st.success("🎉 No fake reviews detected!")
        
        with tab3:
            real_reviews = results_df[results_df['is_fake'] == 0]
            st.markdown(f"### Found {len(real_reviews)} Real Reviews")
            
            if len(real_reviews) > 0:
                for idx, row in real_reviews.iterrows():
                    st.markdown('<div class="real-review">', unsafe_allow_html=True)
                    st.markdown(f"**Confidence: {row['confidence']:.1%}**")
                    st.write(f"📝 {row['review_text']}")
                    st.write(f"⭐ Rating: {row['rating']}")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown(
                    create_download_link(real_reviews, "real_reviews.csv", "📥 Download Real Reviews"),
                    unsafe_allow_html=True
                )
        
        with tab4:
            if show_analytics:
                st.markdown("### 📈 Advanced Analytics")
                
                col_viz1, col_viz2 = st.columns(2)
                
                with col_viz1:
                    fig_pie = px.pie(
                        values=[real_count, fake_count],
                        names=['Real', 'Fake'],
                        title="Review Distribution",
                        color_discrete_map={'Real': '#51cf66', 'Fake': '#ff6b6b'}
                    )
                    fig_pie.update_layout(height=400)
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with col_viz2:
                    fig_hist = px.histogram(
                        results_df, 
                        x='confidence',
                        title="Confidence Distribution",
                        color='prediction',
                        color_discrete_map={'REAL': '#51cf66', 'FAKE': '#ff6b6b'}
                    )
                    fig_hist.update_layout(height=400)
                    st.plotly_chart(fig_hist, use_container_width=True)
                
                col_viz3, col_viz4 = st.columns(2)
                
                with col_viz3:
                    fig_rating = px.box(
                        results_df,
                        x='prediction',
                        y='rating',
                        title="Rating Distribution by Prediction",
                        color='prediction',
                        color_discrete_map={'REAL': '#51cf66', 'FAKE': '#ff6b6b'}
                    )
                    st.plotly_chart(fig_rating, use_container_width=True)
                
                with col_viz4:
                    fig_scatter = px.scatter(
                        results_df,
                        x='rating',
                        y='fake_probability',
                        title="Fake Probability vs Rating",
                        color='prediction',
                        color_discrete_map={'REAL': '#51cf66', 'FAKE': '#ff6b6b'}
                    )
                    st.plotly_chart(fig_scatter, use_container_width=True)
                
                col_viz5, col_viz6 = st.columns(2)
                
                with col_viz5:
                    fig_sentiment = px.scatter(
                        results_df,
                        x='polarity',
                        y='subjectivity',
                        title="Sentiment Analysis",
                        color='prediction',
                        color_discrete_map={'REAL': '#51cf66', 'FAKE': '#ff6b6b'}
                    )
                    st.plotly_chart(fig_sentiment, use_container_width=True)
                
                with col_viz6:
                    fig_words = px.histogram(
                        results_df,
                        x='word_count',
                        title="Word Count Distribution",
                        color='prediction',
                        color_discrete_map={'REAL': '#51cf66', 'FAKE': '#ff6b6b'}
                    )
                    st.plotly_chart(fig_words, use_container_width=True)
                
                st.markdown("### 📥 Download Options")
                
                col_down1, col_down2, col_down3 = st.columns(3)
                
                with col_down1:
                    st.markdown(
                        create_download_link(results_df, "all_results.csv", "📊 All Results"),
                        unsafe_allow_html=True
                    )
                
                with col_down2:
                    if len(fake_reviews) > 0:
                        st.markdown(
                            create_download_link(fake_reviews, "fake_reviews.csv", "❌ Fake Reviews"),
                            unsafe_allow_html=True
                        )
                
                with col_down3:
                    if len(real_reviews) > 0:
                        st.markdown(
                            create_download_link(real_reviews, "real_reviews.csv", "✅ Real Reviews"),
                            unsafe_allow_html=True
                        )
        
        st.markdown("## 💡 Key Insights")
        
        insights_col1, insights_col2 = st.columns(2)
        
        with insights_col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("### 🎯 Detection Accuracy")
            avg_confidence = results_df['confidence'].mean()
            st.markdown(f"**Average Confidence:** {avg_confidence:.1%}")
            
            high_confidence = len(results_df[results_df['confidence'] > 0.8])
            st.markdown(f"**High Confidence Predictions:** {high_confidence}/{total_reviews} ({high_confidence/total_reviews:.1%})")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with insights_col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("### 📈 Quality Metrics")
            
            fake_avg_rating = results_df[results_df['is_fake'] == 1]['rating'].mean() if fake_count > 0 else 0
            real_avg_rating = results_df[results_df['is_fake'] == 0]['rating'].mean() if real_count > 0 else 0
            
            st.markdown(f"**Fake Reviews Avg Rating:** {fake_avg_rating:.2f} ⭐")
            st.markdown(f"**Real Reviews Avg Rating:** {real_avg_rating:.2f} ⭐")
            
            avg_word_count = results_df['word_count'].mean()
            st.markdown(f"**Average Word Count:** {avg_word_count:.0f}")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("## ℹ️ How It Works")
    
    with st.expander("🔍 Detection Algorithm"):
        st.markdown("""
        **Our system analyzes multiple factors to detect fake reviews:**
        
        1. **Text Analysis**
           - Word count and sentence structure
           - Vocabulary diversity
           - Repetition patterns
           - Writing style consistency
        
        2. **Sentiment Analysis**
           - Emotional polarity (positive/negative)
           - Subjectivity levels
           - Sentiment-rating alignment
           - **Detection of mismatched sentiment and ratings**
           - **Positive reviews with low ratings (1-2 stars)**
           - **Negative reviews with high ratings (4-5 stars)**
           - Keyword-based sentiment verification
        
        3. **Spam Detection**
           - Marketing keywords
           - Promotional language
           - Call-to-action phrases
           - Contact information
        
        4. **Pattern Recognition**
           - Excessive punctuation
           - ALL CAPS usage
           - Suspicious URLs
           - Phone numbers and prices
        
        5. **Behavioral Indicators**
           - Rating consistency with text
           - Review length anomalies
           - Generic vs. specific language
        
        **Scoring System:**
        - Each factor contributes to a fake score (0-1)
        - Score > 0.5 = Likely fake
        - Higher confidence = More reliable detection
        """)
    
    with st.expander("📊 Understanding Results"):
        st.markdown("""
        **Result Interpretation:**
        
        - **FAKE (Red)**: Review shows multiple indicators of being fake or spam
        - **REAL (Green)**: Review appears authentic and genuine
        
        **Confidence Levels:**
        - 🟢 **High (>80%)**: Very reliable, strong indicators present
        - 🟡 **Medium (60-80%)**: Moderately reliable, some indicators present
        - 🔴 **Low (<60%)**: Less certain, manual review recommended
        
        **Common Fake Review Indicators:**
        - Overly promotional language
        - Excessive enthusiasm (!!!)
        - Very short or very long reviews
        - **Positive text but gave 1-2 star rating**
        - **Negative text but gave 4-5 star rating**
        - Mismatched sentiment and rating
        - Generic phrases without specifics
        - Spam keywords
        - Poor vocabulary diversity
        """)
    
    with st.expander("📁 Data Format Guide"):
        st.markdown("""
        **Supported Formats:**
        
        **CSV/Excel Format:**
        ```
        review_text,rating,helpful_votes
        "Great product! Very satisfied",5,10
        "Disappointed with quality",2,3
        ```
        
        **JSON Format:**
        ```json
        [
            {
                "review_text": "Excellent service and quality",
                "rating": 5,
                "helpful_votes": 15
            },
            {
                "review_text": "Not worth the price",
                "rating": 2,
                "helpful_votes": 8
            }
        ]
        ```
        
        **Required Fields:**
        - `review_text` (required): The review content
        - `rating` (optional): 1-5 star rating (defaults to 5)
        - `helpful_votes` (optional): Number of helpful votes
        
        **Alternative Column Names:**
        - Text: `review_text`, `text`, `Review`
        - Rating: `rating`, `Rating`
        """)
    
    with st.expander("💡 Tips for Best Results"):
        st.markdown("""
        **For Optimal Detection:**
        
        1. **Include ratings** when available for better accuracy
        2. **Analyze multiple reviews** for pattern detection
        3. **Review high-confidence results first** for efficiency
        4. **Manually verify low-confidence predictions** for accuracy
        5. **Consider context** - some legitimate reviews may be flagged
        
        **Common False Positives:**
        - Very enthusiastic but genuine reviews
        - Technical reviews with specific terminology
        - Reviews in non-standard English
        - Very brief but authentic reviews
        - Sarcastic reviews (may be detected as mismatched)
        
        **Improving Accuracy:**
        - Provide complete review text
        - **Always include rating information for mismatch detection**
        - Analyze batches of reviews together
        - Use the confidence threshold slider
        - Be aware of sarcasm and irony in reviews
        """)
    
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #666; padding: 20px;">
            <p>🔍 <strong>Fake Review Detector AI</strong> • Built with Streamlit & Advanced NLP</p>
            <p>Using rule-based machine learning with sentiment analysis and pattern recognition</p>
            <p><em>No model loading required - Ready to use instantly!</em></p>
            <p style="margin-top: 15px;">
                <strong>Detection Capabilities:</strong><br>
                ✓ Spam Keywords • ✓ Sentiment Analysis • ✓ Pattern Recognition<br>
                ✓ Writing Style Analysis • ✓ Rating Consistency • ✓ Behavioral Indicators
            </p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()