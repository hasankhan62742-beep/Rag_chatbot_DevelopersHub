# 🤖 Context-Aware RAG Chatbot

## 📌 Objective
Build a context-aware conversational chatbot using Retrieval-Augmented Generation (RAG) with LangChain, FAISS vector store, and Groq LLaMA model.

## 🛠️ Technology Stack
- **LLM:** Groq LLaMA 3.3 70B
- **Framework:** LangChain
- **Vector Store:** FAISS
- **Embeddings:** HuggingFace all-MiniLM-L6-v2
- **UI:** Streamlit
- **Platform:** Google Colab

## 📋 Methodology
1. Documents loaded from AI/ML knowledge base
2. Text split into chunks using RecursiveCharacterTextSplitter
3. Chunks converted to embeddings using HuggingFace model
4. Embeddings stored in FAISS vector store
5. User query retrieves top 3 relevant chunks
6. LLaMA LLM generates answer using retrieved context
7. Conversation history maintained for context-aware responses

## 📊 Results
- 16 document chunks indexed in FAISS
- Average response time: ~2 seconds
- Topics covered: Machine Learning, NLP, LLMs, RAG, Neural Networks, Transformers

## 🚀 How to Run
1. Open `RAG_Chatbot_DevelopersHub.ipynb` in Google Colab
2. Add your Groq API key
3. Run all cells
4. Open the Streamlit URL

## 👤 Author
Muhammad Abdul Qadeer  
DevelopersHub Corporation — AI/ML Engineering Intern  
Phase 2 — Task 4# Rag_chatbot_DevelopersHub
