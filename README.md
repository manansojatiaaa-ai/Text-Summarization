# Text Summarization using Natural Language Processing (NLP)

### Project by: Manan Sojatia  
**Course:** Natural Language Processing  
**Academic Year:** 2025  
**Deployed Project:** [Live Demo Link](https://91c7de03-04c9-4aff-b8bb-f5d0ba45b179-00-12fuungu8pt9u.kirk.replit.dev/)

---

## 1. Introduction

This project implements an **Automatic Text Summarization System** using **Natural Language Processing (NLP)**.  
The system efficiently condenses long paragraphs or documents into short, meaningful summaries while retaining the essential information and context.

With the growing volume of digital information, automatic text summarization plays a vital role in improving content consumption and productivity. This project showcases how NLP techniques such as **tokenization**, **word frequency scoring**, and **sentence ranking** can be applied to generate extractive summaries effectively.

---

## 2. Problem Statement

In the modern information era, readers are frequently overwhelmed by large amounts of textual data. Reading entire articles or research papers can be time-consuming.  
This project addresses the challenge of **automatically summarizing long text** into concise, relevant, and readable summaries.

The goal is to:
- Reduce text length without losing meaning.  
- Extract the most informative sentences.  
- Improve comprehension and reading efficiency.

---

## 3. Objectives

- To preprocess raw textual data for analysis.  
- To identify and rank important sentences using NLP.  
- To generate coherent, concise summaries.  
- To build a user-friendly web interface for interaction.  

---

## 4. Features

- Summarizes any given text instantly.  
- Provides accurate and readable summaries.  
- Clean and intuitive web interface.  
- Lightweight, efficient, and works in real-time.  
- Easy to deploy and access online.  

---

## 5. Technologies Used

| Component | Technology / Library |
|------------|----------------------|
| Programming Language | Python 3 |
| Web Framework | Flask |
| NLP Libraries | NLTK, spaCy |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Replit |
| Version Control | GitHub |

---

## 6. Methodology

The summarization process follows a systematic NLP-based approach:

## Step 1: Text Preprocessing
- Convert text to lowercase.  
- Remove punctuation, stopwords, and special symbols.  
- Tokenize text into sentences and words.

## Step 2: Word Frequency Calculation
- Calculate the frequency of each word.  
- Normalize frequencies to ensure fair weighting.  

## Step 3: Sentence Scoring
- Each sentence is scored based on the sum of frequencies of its words.  
- Higher-scoring sentences represent more important content.

## Step 4: Summary Extraction
- Select top N highest-scoring sentences.  
- Combine them in original order to form the final summary.

---

## 7. Workflow Diagram

**Input Text → Text Preprocessing → Word Frequency Calculation → Sentence Scoring → Summary Extraction → Output Summary**

---
## Installation and Setup

Follow these quick steps to set up and run the project locally:

**Clone the Repository**
git clone https://github.com/mananso/Text-Summarization-NLP.git
cd Text-Summarization-NLP

**Install Dependencies**
pip install -r requirements.txt

**Download NLTK Data
python**
import nltk
nltk.download('punkt')
nltk.download('stopwords')
exit()

**Run the Flask Application**
python app.py

**Open in Browser**
http://127.0.0.1:5000/
