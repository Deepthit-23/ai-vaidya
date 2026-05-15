from ingest import ingest
from retriever import load_retriever, retrieve_chunks
from qa import get_answer, get_source_snippets

def main():
    # Step 1: Make sure vector store exists
    ingest()
    
    # Step 2: Load retriever
    vector_store = load_retriever()
    
    print("\n" + "="*50)
    print("🌿 Welcome to AI Vaidya!")
    print("Ask questions about Ayurveda based on Charaka Samhita")
    print("Type 'quit' to exit")
    print("="*50 + "\n")
    
    while True:
        question = input("Your Question: ").strip()
        
        if question.lower() in ["quit", "exit", "bye"]:
            print("Goodbye! 🙏")
            break
            
        if not question:
            continue
        
        # Step 3: Retrieve relevant chunks
        chunks = retrieve_chunks(question, vector_store)
        
        # Step 4: Generate answer
        answer = get_answer(question, chunks)
        
        # Step 5: Show answer + sources
        print("\n" + "="*50)
        print("📖 Answer:")
        print(answer)
        
        print("\n📚 Sources from Charaka Samhita:")
        snippets = get_source_snippets(chunks)
        for s in snippets:
            print(f"\n[Source {s['chunk_num']}]")
            print(s['text'])
        
        print("="*50 + "\n")

if __name__ == "__main__":
    main()