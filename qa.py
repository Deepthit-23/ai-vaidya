import ollama
from config import OLLAMA_MODEL

def build_prompt(question, chunks):
    # Combine retrieved chunks into context
    context = "\n\n---\n\n".join([chunk.page_content for chunk in chunks])
    
    prompt = f"""You are AI Vaidya, an expert Ayurvedic assistant. 
You answer questions ONLY based on the provided context from Charaka Samhita.
If the answer is not found in the context, say "I couldn't find information about this in Charaka Samhita."
Do NOT make up or add information outside the context.

Context from Charaka Samhita:
{context}

Question: {question}

Answer clearly and in simple English:"""
    
    return prompt

def get_answer(question, chunks):
    print("🤔 Generating answer with Ollama...")
    
    prompt = build_prompt(question, chunks)
    
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are AI Vaidya, a knowledgeable Ayurvedic assistant. Answer only from the given context. Be accurate and helpful."
            },
            {
                "role": "user", 
                "content": prompt
            }
        ]
    )
    
    answer = response['message']['content']
    return answer

def get_source_snippets(chunks):
    snippets = []
    for i, chunk in enumerate(chunks):
        snippet = {
            "chunk_num": i + 1,
            "text": chunk.page_content[:300] + "..."  # first 300 chars
        }
        snippets.append(snippet)
    return snippets