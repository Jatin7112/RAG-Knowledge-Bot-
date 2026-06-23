from flask import Flask, render_template, jsonify, request
import requests
import json
import re
import os
from collections import defaultdict
import math

app = Flask(__name__)

DATA_FILE = "data.txt"  # RAG knowledge base file

# API Configuration
RAPIDAPI_KEY = "YOUR_API_KEY"
OPENAI21_API_URL = "YOUR_API_URL"

# Global variables for RAG functionality
rag_chunks = []
rag_index = None

def tokenize(text):
    """Tokenize text for RAG functionality"""
    return re.sub(r'[^a-z0-9\s]', ' ', text.lower()).split()

def chunk_text(text):
    """Split text into manageable chunks"""
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    MAX_CHUNK_SIZE = 600
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        if len(para) <= MAX_CHUNK_SIZE:
            chunks.append(para)
        else:
            # Split long paragraphs
            start = 0
            while start < len(para):
                end = min(start + MAX_CHUNK_SIZE, len(para))
                chunk = para[start:end]
                
                # Try to break at sentence boundary
                if end < len(para):
                    last_period = chunk.rfind('. ')
                    if last_period > 200:
                        end = start + last_period + 1
                        chunk = para[start:end]
                
                chunks.append(chunk.strip())
                start = end
    
    return chunks

def build_index(chunks):
    """Build TF-IDF index for RAG"""
    N = len(chunks)
    tf = []
    df = defaultdict(int)
    vocab = set()
    
    # Calculate term frequencies and document frequencies
    for chunk in chunks:
        tokens = tokenize(chunk)
        token_counts = defaultdict(int)
        
        for token in tokens:
            if len(token) > 1:  # Filter short tokens
                token_counts[token] += 1
                vocab.add(token)
        
        tf.append(dict(token_counts))
        
        # Document frequency
        for token in set(tokens):
            if len(token) > 1:
                df[token] += 1
    
    # Calculate IDF
    idf = {}
    for token in vocab:
        idf[token] = math.log(1 + (N / (df[token] + 1)))
    
    return {'tf': tf, 'idf': idf, 'N': N}

def score_query(query, index, chunks):
    """Score chunks based on query relevance"""
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    
    # Calculate query term weights
    query_counts = defaultdict(int)
    for token in query_tokens:
        query_counts[token] += 1
    
    query_weights = {}
    for token, count in query_counts.items():
        idf_score = index['idf'].get(token, 0)
        query_weights[token] = count * idf_score
    
    # Score each chunk
    results = []
    for i, chunk in enumerate(chunks):
        score = 0
        tf_dict = index['tf'][i]
        
        for token, query_weight in query_weights.items():
            tf_score = tf_dict.get(token, 0)
            if tf_score > 0:
                score += tf_score * query_weight
        
        if score > 0:
            results.append({
                'index': i,
                'score': score,
                'text': chunk
            })
    
    results.sort(key=lambda x: x['score'], reverse=True)
    return results

def extract_key_points(text, query):
    """Extract key points from text based on query"""
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 10]
    
    if len(sentences) <= 2:
        return [text]
    
    query_words = tokenize(query)
    scored_sentences = []
    
    for sentence in sentences:
        score = 0
        sent_tokens = tokenize(sentence)
        
        # Score based on query word matches
        for q_word in query_words:
            if q_word in sent_tokens:
                score += 2
        
        # Boost important keywords
        important_words = ['required', 'must', 'eligibility', 'criteria', 'minimum', 
                         'maximum', 'age', 'qualification', 'important', 'note', 
                         'exam', 'score', 'percentage', 'marks', 'process', 'steps']
        
        for word in important_words:
            if word in sentence.lower():
                score += 1
        
        # Boost sentences with numbers/dates/percentages
        if re.search(r'\b\d+[%]?\b', sentence):
            score += 1
        
        # Penalize very long sentences
        if len(sentence) > 150:
            score -= 0.5
        
        scored_sentences.append({'sentence': sentence, 'score': score})
    
    # Sort by score and select top sentences
    scored_sentences.sort(key=lambda x: x['score'], reverse=True)
    
    key_points = []
    total_length = 0
    max_length = 400
    
    for item in scored_sentences:
        if item['score'] > 0 and total_length + len(item['sentence']) < max_length:
            key_points.append(item['sentence'])
            total_length += len(item['sentence'])
            
            if len(key_points) >= 5:
                break
    
    # Fallback if no high-scoring sentences
    if not key_points:
        return sentences[:3]
    
    return key_points

def highlight_terms(text, terms):
    """Highlight search terms in text"""
    if not terms:
        return text
    
    pattern = r'\b(' + '|'.join(re.escape(term) for term in terms if term) + r')\b'
    return re.sub(pattern, r'<mark>\1</mark>', text, flags=re.IGNORECASE)

def initialize_rag():
    """Initialize RAG system by loading and indexing the data file"""
    global rag_chunks, rag_index
    
    try:
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, 'r', encoding='utf-8') as f:
                text = f.read()
            
            rag_chunks = chunk_text(text)
            rag_index = build_index(rag_chunks)
            print(f"RAG system initialized with {len(rag_chunks)} chunks")
            return True
        else:
            print(f"Data file {DATA_FILE} not found")
            return False
    except Exception as e:
        print(f"Error initializing RAG: {e}")
        return False


# Initialize RAG system
initialize_rag()

@app.route('/')
def index():
    """Main page with Knowledge Bot"""
    return render_template('RAG_interface.html',
                         rag_available=rag_index is not None)


@app.route('/api/ask', methods=['POST'])
def api_ask():
    try:
        data = request.json
        query = data.get('query', '').strip()

        if not query:
            return jsonify({'error': 'No query provided'}), 400

        # Retrieve context
        results = score_query(query, rag_index, rag_chunks)

        context = ""
        if results:
            top_chunks = results[:3]
            context = "\n\n".join([item['text'] for item in top_chunks])

        prompt = f"""
Use the following information to answer the question.

Context:
{context}

Question:
{query}

Give a detailed answer in at least 3-4 lines.
If the answer is not present in the context, answer from your own knowledge.
"""

        headers = {
            "Content-Type": "application/json",
            "x-rapidapi-host": "open-ai21.p.rapidapi.com",
            "x-rapidapi-key": RAPIDAPI_KEY
        }

        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "web_access": False
        }

        response = requests.post(
            OPENAI21_API_URL,
            headers=headers,
            json=payload,
            timeout=60
        )

        print("STATUS =", response.status_code)
        print("RAW RESPONSE =", response.text)

        if response.status_code != 200:
            return jsonify({
                "answer": f"API Error: {response.text}"
            })

        result = response.json()

        answer = ""

        # Extract response safely
        if isinstance(result, dict):

            if "result" in result:
                answer = result["result"]

            elif "response" in result:
                answer = result["response"]

            elif "message" in result:
                answer = result["message"]

            elif "content" in result:
                answer = result["content"]

            elif "data" in result:
                answer = str(result["data"])

        if not answer:
            answer = str(result)

        return jsonify({
            "answer": answer,
            "type": "llm_rag"
        })

    except Exception as e:
        print("ERROR =", e)
        return jsonify({
            "answer": str(e)
        })
    
if __name__ == "__main__":
    app.run(debug=True)