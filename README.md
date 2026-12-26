# 🏡 Real Estate RAG Application

An AI-powered **Retrieval-Augmented Generation (RAG)** application that allows users to ask questions about real estate and home loan information from multiple URLs. The application retrieves relevant information from indexed web documents and generates context-aware responses using a Large Language Model (LLM).

## 🚀 Project Overview

Traditional LLMs may generate inaccurate answers or lack access to the latest domain-specific information.

This application addresses these limitations by implementing a RAG pipeline that:
- Extracts content from user-provided URLs.
- Splits documents into smaller, manageable chunks.
- Converts text chunks into vector embeddings.
- Stores embeddings in a ChromaDB vector database.
- Retrieves relevant chunks based on user queries.
- Uses an LLM to generate answers grounded in retrieved context.

## 🏗️ Architecture

The application follows a Retrieval-Augmented Generation architecture.

### 1. Document Ingestion Pipeline

1. **URL Loading:** Extracts content from web pages using `UnstructuredURLLoader`.
2. **Text Splitting:** Uses `RecursiveCharacterTextSplitter` to divide documents into smaller chunks with overlapping text.
3. **Embedding Generation:** Converts document chunks into numerical vector representations using a Hugging Face embedding model.
4. **Vector Storage:** Stores embeddings and associated document metadata in ChromaDB.

### 2. Query Processing Pipeline

1. **User Query:** Accepts a natural language question through the Streamlit interface.
2. **Query Embedding:** Converts the question into a vector using the same embedding model.
3. **Similarity Search:** Retrieves the most relevant document chunks from ChromaDB.
4. **Context Preparation:** Passes the retrieved documents as context to the LLM.
5. **Answer Generation:** Uses the Groq-hosted LLM to generate a context-aware response.
6. **Source Attribution:** Displays the source URLs associated with the retrieved information.

## 🔄 RAG Workflow

```text
             DOCUMENT INGESTION
                     |
              User Provided URLs
                     |
              URL Document Loader
                     |
              Text Preprocessing
                     |
              Document Chunking
                     |
             Embedding Generation
                     |
               ChromaDB
              Vector Storage
                     |
========================================
                     |
                USER QUERY
                     |
              Query Embedding
                     |
              Similarity Search
                     |
             Relevant Documents
                     |
             Context + Prompt
                     |
                Groq LLM
                     |
              Generated Answer
                     |
              Source References
```

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| LangChain | RAG pipeline orchestration |
| Groq | LLM inference |
| Hugging Face | Text embedding generation |
| ChromaDB | Vector database |
| Streamlit | Interactive web interface |
| Unstructured | Web document extraction |

## 📂 Project Structure

```text
Real_estate_RAG/
│
├── main.py                 # Streamlit application
├── rag.py                  # RAG pipeline implementation
├── requirements.txt        # Project dependencies
├── .env                    # Environment variables
├── .gitignore              # Git ignored files
│
└── chroma_db/              # Persistent vector database
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or above
- Groq API key

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Real_estate_RAG
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

### 5. Run the application

```bash
streamlit run main.py
```

The application will be available at:

```text
http://localhost:8501
```

## 💡 Features

- **URL-based Knowledge Ingestion:** Dynamically ingests information from multiple web pages.
- **Semantic Search:** Retrieves documents based on contextual similarity rather than exact keyword matching.
- **Context-Aware Responses:** Generates answers using retrieved document context.
- **Source Attribution:** Provides source URLs to help users verify generated answers.
- **Interactive UI:** Provides a simple Streamlit interface for document ingestion and question answering.

## 🔮 Future Enhancements

- Implement a reranking model to improve retrieval relevance.
- Add hybrid search combining semantic and keyword-based retrieval.
- Introduce conversation memory for multi-turn question answering.
- Implement metadata filtering for domain-specific retrieval.
- Add document-level evaluation using metrics such as Faithfulness, Answer Relevancy, and Context Precision.
- Improve hallucination detection and fallback handling.

## 👩‍💻 Learning Outcomes

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG).
- Vector embeddings and semantic search.
- Vector database integration.
- LLM integration using Groq.
- Document processing and chunking strategies.
- LangChain retrieval chains.
- Building interactive GenAI applications using Streamlit.

---

**Developed using Python, LangChain, and Generative AI.**