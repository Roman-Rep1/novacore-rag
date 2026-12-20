import json # Built-in Python module for reading and parsing JSON files
from langchain_core.documents import Document # LangChain class for representing text documents with metadata
from langchain_huggingface import HuggingFaceEmbeddings # LangChain integration for converting text into numerical embeddings
from langchain_postgres import PGVector # LangChain integration for storing and searching vectors in PostgreSQL

# Algorithm: Load service records from JSON (services.json) -> Convert Them Into LangChain Documents -> Generate Embeddings Using Embedding Model -> Store Everything in PostgreSQL Using PGVector

# 1. LOAD DATA FROM JSON 

# Open the JSON file "services.json" and convert its contents into Python object "services" (in our case "services" becomes a list of dictionaries (one per service))
with open("data/services.json", "r", encoding="utf-8") as file:
    services = json.load(file)

# 2. CREATION OF LANGCHAIN DOCUMENTS 
 
documents = [] # List where all LangChain Documents (i.e. objects) will be stored 

# Iterate through each service dictionary from the JSON file
for service in services: 

    content = "\n".join( # Convert the dictionary into a multiline string 
        f"{key}: {value}"
        for key, value in service.items()
    )

    document = Document( # Create a Document object containing page_content (the service info as plain text) & metadata (structured info about the service)
        page_content=content, # Document is LangChain's standard format for representing text together with its metadata
        metadata={
            "service_id": service["id"],
            "name": service["name"],
            "category": service["category"]
        }
    )

    documents.append(document) # Add created Document object to the documents list

print(f"Created {len(documents)} documents") # Simple Test 

# 3. THE EMBEDDING MODEL INITIALIZATION

embeddings = HuggingFaceEmbeddings(  # Create an object of the HuggingFaceEmbeddings class that uses the all-MiniLM-L6-v2 model to convert text into numerical vectors (embeddings) with 384 dimensions
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Embedding Model Test - Display the vector dimension and its first 5 values 
test_text = "NovaCore Backup Service performs backups every 6 hours."
test_vector = embeddings.embed_query(test_text)
print("Vector dimensions:", len(test_vector))
print("First 5 values:", test_vector[:5])

# 5. CONFIGURE POSTGRESQL CONNECTION 
CONNECTION_STRING = (  # Format: postgresql+psycopg://username:password@host:port/database
    "postgresql+psycopg://postgres:password"
    "@localhost:5433/rag_db"
)

# 6. INITIALIZE THE VECTOR STORE

vector_store = PGVector( # Create a PGVector object that acts as an interface between our Python app and PostgreSQL. Parameters:
    embeddings=embeddings, # -embedding: the object used to generate numerical vectors (created above)
    collection_name="novacore_services", # -collection_name: logical group of documents in PostgreSQL
    connection=CONNECTION_STRING,
    use_jsonb=True # - use_jsonb=True: store document metadata in JSONB format 
)

print("PGVector initialized successfully.") # Simple Test 

# 8. PREPARE DOCUMENT IDS 

document_ids = [service["id"] for service in services] # Extract unique ID from each service dictionary using List Comprehension: Iterate through every service in 'services' -> Extract service["id"] -> Collect the values into a new list

# 9. STORE DOCUMENTS AND EMBEDDINGS 

vector_store.add_documents( # Store documents and their corresponding IDs in PostgreSQL
    documents=documents,
    ids=document_ids
)

print(f"Successfully stored {len(documents)} documents in PostgreSQL.") 
  