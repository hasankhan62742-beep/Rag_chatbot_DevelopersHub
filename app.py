"""Context-Aware RAG Chatbot — Streamlit app.

Retrieval-Augmented Generation with LangChain, FAISS and Groq LLaMA 3.3 70B.
The Groq API key is NEVER stored in this repo — add it in Streamlit
Secrets as GROQ_API_KEY (App settings -> Secrets) before deploying.
"""
import os
import streamlit as st

st.set_page_config(page_title="AI/ML RAG Chatbot", page_icon="🤖")
st.title("🤖 AI/ML Expert Chatbot")
st.caption("Powered by RAG + LangChain + Groq LLaMA 3.3 70B")

RAW_TEXTS = [('Machine Learning', 'Machine learning (ML) is a field of artificial intelligence that uses statistical techniques to give computer systems the ability to learn from data without being explicitly programmed. ML algorithms build a model based on sample data, known as training data, in order to make predictions or decisions. Machine learning is used in many applications such as email filtering, speech recognition, computer vision, and recommendation systems. Supervised learning, unsupervised learning, and reinforcement learning are the three main types of machine learning.'), ('Neural Networks', 'A neural network is a series of algorithms that attempts to recognize underlying relationships in a set of data through a process that mimics the way the human brain operates. Neural networks consist of layers of interconnected nodes or neurons. Deep learning uses neural networks with many layers, called deep neural networks. These networks can learn representations of data with multiple levels of abstraction. Convolutional Neural Networks (CNNs) are used for image recognition while Recurrent Neural Networks (RNNs) are used for sequential data like text.'), ('Natural Language Processing', 'Natural language processing (NLP) is a subfield of linguistics and artificial intelligence concerned with the interactions between computers and human language. NLP involves programming computers to process and analyze large amounts of natural language data. Key NLP tasks include text classification, sentiment analysis, named entity recognition, machine translation, question answering, and text summarization. Modern NLP relies heavily on transformer models like BERT and GPT which use attention mechanisms to understand context in text.'), ('Large Language Models', 'Large language models (LLMs) are deep learning models trained on massive amounts of text data. They can generate human-like text, answer questions, write code, and perform many language tasks. GPT-4, LLaMA, and Gemini are examples of LLMs. LLMs use transformer architecture with self-attention mechanisms. They are trained using next-token prediction on billions of text documents. Fine-tuning and prompt engineering are techniques used to adapt LLMs for specific tasks. LLMs have limitations including hallucination, bias, and knowledge cutoffs.'), ('Retrieval Augmented Generation', 'Retrieval-Augmented Generation (RAG) is an AI technique that combines information retrieval with text generation. In RAG, when a user asks a question, the system first retrieves relevant documents from a knowledge base, then uses those documents as context for a language model to generate an accurate answer. RAG reduces hallucination in LLMs by grounding responses in retrieved facts. Vector databases like FAISS and Chroma store document embeddings for fast similarity search. RAG is widely used in chatbots, question answering systems, and enterprise AI applications.'), ('Transformers', 'The transformer is a deep learning architecture introduced in 2017 in the paper Attention Is All You Need. Transformers use self-attention mechanisms to process sequential data in parallel, making them much faster to train than RNNs. The encoder-decoder structure is used for translation tasks. BERT uses only the encoder for understanding tasks while GPT uses only the decoder for generation tasks. Transformers have revolutionized NLP and are now used in computer vision, audio processing, and reinforcement learning.'), ('Vector Embeddings', 'Vector embeddings are numerical representations of data such as text, images, or audio in a high-dimensional vector space. Words or sentences with similar meanings have embeddings that are close together in this space. Embedding models like sentence-transformers convert text into dense vectors of fixed dimensions. These vectors enable semantic search where you can find similar content based on meaning rather than exact keyword matching. Popular embedding models include all-MiniLM-L6-v2, text-embedding-ada-002, and BGE embeddings.'), ('FAISS Vector Store', 'FAISS (Facebook AI Similarity Search) is a library for efficient similarity search and clustering of dense vectors. It is used to store and search through millions of vector embeddings quickly. FAISS indexes vectors and allows fast nearest neighbor search. In RAG systems, document chunks are converted to embeddings and stored in FAISS. When a query comes in, it is also converted to an embedding and FAISS finds the most similar document embeddings. FAISS supports both CPU and GPU operations and can handle billions of vectors.')]


@st.cache_resource
def setup_rag():
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    docs = [Document(page_content=text, metadata={"source": title})
            for title, text in RAW_TEXTS]
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 3})


def get_llm():
    from langchain_groq import ChatGroq
    key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
    if not key:
        return None
    return ChatGroq(api_key=key, model="llama-3.3-70b-versatile", temperature=0.7)


retriever = setup_rag()
llm = get_llm()
if llm is None:
    st.warning("Add your Groq API key in Streamlit Secrets as GROQ_API_KEY to enable answers. "
               "Retrieved context is shown below without the LLM until then.")

if "messages" not in st.session_state:
    st.session_state.messages = []
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Ask about Machine Learning, NLP, LLMs, RAG..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    docs = retriever.invoke(prompt)
    context = "\n\n".join(d.page_content for d in docs)
    sources = sorted({d.metadata.get("source", "") for d in docs})
    with st.chat_message("assistant"):
        if llm is None:
            answer = ("I found this in the knowledge base (add GROQ_API_KEY in Secrets for full answers):\n\n"
                      + context[:1200])
        else:
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.output_parsers import StrOutputParser
            chain = (ChatPromptTemplate.from_messages([
                ("system", "You are a helpful AI/ML expert assistant. "
                 "Answer using ONLY the provided context. "
                 "If the answer is not in the context, say you do not have that information.\nContext: {context}"),
                ("human", "{question}"),
            ]) | llm | StrOutputParser())
            answer = chain.invoke({"context": context, "question": prompt})
        st.markdown(answer)
        st.caption("Sources: " + ", ".join(sources))
    st.session_state.messages.append({"role": "assistant", "content": answer})
