import os
import fitz  # pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from config import DATA_PATH, VECTOR_STORE_PATH, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL

def load_pdf(path):
    print(f"📖 Loading PDF: {path}")
    doc = fitz.open(path)
    full_text = ""
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():  # skip empty pages
            full_text += f"\n[Page {page_num + 1}]\n{text}"
    print(f"✅ Loaded {len(doc)} pages")
    return full_text

def chunk_text(text):
    print("✂️ Chunking text...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "]  # respects paragraph structure
    )
    chunks = splitter.create_documents([text])
    print(f"✅ Created {len(chunks)} chunks")
    return chunks

def build_vector_store(chunks):
    print("🔢 Creating embeddings (this takes 3-5 mins for first time)...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )
    print("💾 Building FAISS vector store...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Save to disk so we don't rebuild every time
    os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
    vector_store.save_local(VECTOR_STORE_PATH)
    print(f"✅ Vector store saved to {VECTOR_STORE_PATH}")
    return vector_store

def ingest():
    # Check if vector store already exists
    if os.path.exists(os.path.join(VECTOR_STORE_PATH, "index.faiss")):
        print("⚡ Vector store already exists! Skipping ingestion.")
        print("💡 Delete the vector_store/ folder to rebuild.")
        return
    
    text = load_pdf(DATA_PATH)
    chunks = chunk_text(text)
    build_vector_store(chunks)
    print("\n🎉 Ingestion complete! Ready to answer questions.")

if __name__ == "__main__":
    ingest()