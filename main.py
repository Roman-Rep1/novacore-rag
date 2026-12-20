from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain_ollama import ChatOllama # LangChain's Python interface for communicating with Ollama (software that runs LLMs locally on computer) 
                                    
# Algorithm: User Question -> Embedding Model -> PGVector + PostgreSQL -> Build Context + Prompt -> Ollama + Qwen2.5:3b -> Generated Answer 

question = "How often does NovaCore back up its critical systems?" # In real app would be: question = input("Enter your question: ")

# Initialize the embedding model for user's questions to convert them into vectors and perform similarity serach later  
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

CONNECTION_STRING = (
    "postgresql+psycopg://postgres:password"
    "@localhost:5433/rag_db"
)

vector_store = PGVector(
    embeddings=embeddings,
    collection_name="novacore_services",
    connection=CONNECTION_STRING,
    use_jsonb=True
)

llm = ChatOllama( # Through this object Python will pass questions to an LLM 
    model="qwen2.5:3b", # The actual LLM that processes prompts and generates answers 
    temperature=0
)

# Pure LLM Answer - No RAG 
baseline_response = llm.invoke(question)
print(baseline_response.content)

# Semantic Search - RAG Implementation 
results = vector_store.similarity_search_with_score( # results object stores list of tuples of the form [(document(...), score), ...], where document = founded Document object, score = distance between vectors 
    query=question,
    k=3 # NC-03 sometimes ends up in 2nd place 
)

for rank, (document, score) in enumerate(results, start=1):
    print(
        f"{rank}. "
        f"{document.metadata['service_id']} | "
        f"{document.metadata['name']} | "
        f"Distance: {score:.4f}"
    ) 

# When writing enumerate(results, start=1), we get a sequence of elements of the form: 
# (1, (document, score)) 
# (2, (document, score))
# (3, (document, score))
# With real values for document and score. results 

# После поиска у нас есть список results, но Qwen должна получать Python-объекты Document. Ей нужен обычный текст, поэтому мы извлекаем document.page_content из каждого найденного документа. 

# Combine Retrieved Documents Into a Single Context: Transition From Retrieval to Generation  
context = "\n\n".join(
    document.page_content
    for document, _ in results # the underscore (_) represents an intentionally unused value (score)
)

print("\nRETRIEVED CONTEXT:")
print(context)

# RAG PROMPT CREATION  
# Now we have 2 variables - question and context. We need to combine them along with instructions for our LLM: 

rag_prompt = f"""
You are an internal IT assistant for NovaCore.

Answer the user's question using ONLY the information
provided in the context below.

If the context does not contain the answer,
say: "The information is not available in the provided context."

Do not invent or assume any facts.

CONTEXT: 
{context}

QUESTION: 
{question}

ANSWER: 
"""

rag_response = llm.invoke(rag_prompt)
print(rag_response.content) 

# rag_response vs baseline_response
print("\n" + "=" * 60)
print("FINAL COMPARISON")
print("=" * 60)

print("\nQUESTION:")
print(question)

print("\nPURE LLM:")
print(baseline_response.content)

print("\nRAG:")
print(rag_response.content)

