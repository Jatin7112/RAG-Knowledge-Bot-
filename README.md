# 🧠 RAG Knowledge Bot

A Flask-based Retrieval-Augmented Generation (RAG) chatbot that answers user queries using a local knowledge base (`data.txt`) and an external LLM API. The system retrieves relevant information from the knowledge base and generates detailed responses through the AI model.

---

## 🚀 Features

- 📚 Retrieval-Augmented Generation (RAG)
- 🔍 TF-IDF based document retrieval
- 🤖 AI-powered answer generation
- 💬 Interactive chat interface
- ⚡ Flask backend with REST API
- 📄 Local knowledge base support
- 🎨 Responsive HTML/CSS frontend

---

## 📁 Project Structure

```
.
├── RAG_bot.py          # Flask backend and RAG implementation
├── RAG_interface.html  # Frontend interface
├── data.txt            # Knowledge base
└── README.md
```

---

## ⚙️ Technologies Used

- Python
- Flask
- HTML/CSS/JavaScript
- Requests
- TF-IDF Retrieval
- AI21/OpenAI API (via RapidAPI)

---

## 🔧 Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/rag-knowledge-bot.git
cd rag-knowledge-bot
```

### 2. Install dependencies

```bash
pip install flask requests
```

### 3. Configure API credentials

In `RAG_bot.py`, replace:

```python
RAPIDAPI_KEY = "YOUR_API_KEY"
OPENAI21_API_URL = "YOUR_API_URL"
```

with your actual API key and endpoint.

### 4. Add your knowledge base

Place your text data inside:

```
data.txt
```

---

## ▶️ Running the Application

Start the Flask server:

```bash
python RAG_bot.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## 🔄 How It Works

1. The system loads and chunks `data.txt`.
2. A TF-IDF index is created for retrieval.
3. User queries are matched with relevant chunks.
4. Retrieved context is combined with the question.
5. The prompt is sent to the LLM API.
6. The generated answer is displayed in the chat interface.

---

## Example Query

**User:**

```
What is Machine Learning?
```

**Bot:**

```
Machine Learning is a branch of Artificial Intelligence that enables systems to learn from data and improve their performance without being explicitly programmed. It is widely used in classification, prediction, and recommendation systems.
```

---

## 📷 Interface

- Interactive chat UI
- Typing animation
- Error handling
- Responsive design

---

## Future Improvements

- Vector database support (FAISS/ChromaDB)
- Sentence Transformers embeddings
- Multi-document support
- Chat history memory
- Source citations
- Streaming responses

---

## Author

**Jatin Rajoria**

AI Enthusiast | Python Developer | Generative AI Learner

---

## License

This project is open-source and available under the MIT License.