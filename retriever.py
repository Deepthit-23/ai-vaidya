from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from config import VECTOR_STORE_PATH, EMBEDDING_MODEL, TOP_K_RESULTS

def load_retriever():
    print("⚡ Loading vector store...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )
    vector_store = FAISS.load_local(
        VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("✅ Vector store loaded!")
    return vector_store

def retrieve_chunks(query, vector_store):
    print(f"\n🔍 Searching for: {query}")
    results = vector_store.similarity_search(query, k=TOP_K_RESULTS)
    return results