# NovaCore RAG

A fully local Retrieval-Augmented Generation (RAG) prototype for answering questions about fictional internal IT services. It combines semantic search over PostgreSQL/pgvector with a locally hosted Qwen2.5:3b language model.

## Overview

NovaCore is a fictional technology organization. Its knowledge base contains **8 original IT-service records** (`NC-01`–`NC-08`) covering asset management, employee services, backups, authentication, monitoring, deployments, logging, and database infrastructure. Each record includes a description and service-specific technical attributes unavailable to a general-purpose language model.

The application demonstrates the difference between answering a question using an LLM alone and answering it with retrieved internal documentation.

## Tech stack

| Component | Purpose |
| --- | --- |
| Python + LangChain | Document processing and RAG orchestration |
| `sentence-transformers/all-MiniLM-L6-v2` | Local text embeddings (384 dimensions) |
| PostgreSQL 16 + pgvector | Document, metadata, and vector storage; similarity search |
| Docker | Local PostgreSQL container |
| Ollama + `qwen2.5:3b` | Local response generation |

## How it works

**Ingestion** (`ingest.py`):

```text
services.json → LangChain Documents (text + metadata)
              → Hugging Face embeddings
              → PGVector → PostgreSQL
```

**Question answering** (`main.py`):

```text
User question ────────────────────────────→ Qwen (without context) → Baseline answer
      │
      └→ Query embedding → pgvector similarity search (top 3)
                         → Retrieved document text
                         → Context-grounded prompt → Qwen → RAG answer
```

Embeddings identify semantically related records; original text supplies facts for the answer; metadata identifies the retrieved source. Ingestion and question answering are separate so documents do not need to be re-embedded for every query.

## Project structure

```text
novacore-rag/
├── data/
│   └── services.json       # Eight fictional service records
├── ingest.py               # Prepare and store document embeddings
├── main.py                 # Semantic search and Pure LLM vs RAG comparison
├── requirements.txt        # Python dependencies
└── README.md
```

## Setup

**Prerequisites:** Python with `venv`, Docker Desktop (Linux containers), and [Ollama](https://ollama.com/). Internet access is needed for initial package, image, and model downloads; inference and retrieval run locally afterward.

Commands below use **PowerShell on Windows**. Run them from the project root.

### 1. Install Python dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Create PostgreSQL with pgvector

```powershell
docker pull pgvector/pgvector:pg16
docker volume create rag_pgdata

docker run -d --name pgvector-rag `
  -e POSTGRES_USER=postgres `
  -e POSTGRES_PASSWORD=password `
  -e POSTGRES_DB=rag_db `
  -p 127.0.0.1:5433:5432 `
  -v rag_pgdata:/var/lib/postgresql/data `
  pgvector/pgvector:pg16
```

Enable pgvector for the database:

```powershell
docker exec -it pgvector-rag psql -U postgres -d rag_db -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

The sample uses development-only credentials matching the connection string in `ingest.py` and `main.py`. **Change the credentials and use environment variables before using this beyond a local demo.** Port `5433` on the host maps to port `5432` in the container.

If the container already exists, do not run `docker run` again. Start it with:

```powershell
docker start pgvector-rag
```

### 3. Download the local LLM

```powershell
ollama pull qwen2.5:3b
ollama list
```

Ensure the Ollama service is running before invoking `main.py`.

### 4. Ingest the dataset

```powershell
python ingest.py
```

The script converts each JSON record to a LangChain `Document`, generates a 384-dimensional embedding, and stores the document text, JSONB metadata, and vector in the `novacore_services` collection. Run ingestion for initial setup or when source records change; it is **not** required for subsequent queries. Re-ingestion does not automatically remove deleted source records.

### 5. Run the RAG comparison

```powershell
python main.py
```

The script sends the fixed example question directly to Qwen (baseline), retrieves the three nearest documents, builds a context-grounded prompt, and displays the RAG answer and final comparison. Edit the `question` variable in `main.py` to test another fact.

## Verify the database

Check container status:

```powershell
docker ps
```

Open PostgreSQL:

```powershell
docker exec -it pgvector-rag psql -U postgres -d rag_db
```

Run the following inside `psql`:

```sql
-- Confirm that pgvector is enabled.
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';

-- Confirm the collection exists.
SELECT name FROM langchain_pg_collection;

-- List stored service records and vector dimensions.
SELECT e.id,
       e.cmetadata->>'name' AS service_name,
       vector_dims(e.embedding) AS dimensions
FROM langchain_pg_embedding AS e
JOIN langchain_pg_collection AS c ON e.collection_id = c.uuid
WHERE c.name = 'novacore_services'
ORDER BY e.id;

-- Inspect a source document used by the example query.
SELECT id, document, cmetadata
FROM langchain_pg_embedding
WHERE id = 'NC-03';
```

Expected: **8 records**, each with a **384-dimensional** embedding. Record `NC-03` specifies `backup_frequency: Every 6 hours`. Exit `psql` with `\q`.

## Example result

**Question:** *How often does NovaCore back up its critical systems?*

In the observed run, vector retrieval ranked `NC-05` first (distance `0.4700`), `NC-03` second (`0.4767`), and `NC-08` third (`0.5486`). Using `k=3` included the correct backup record even though it was not the nearest result.

- **Pure LLM:** Offered general backup-frequency possibilities and advised consulting internal documentation; it did not identify NovaCore's exact schedule.
- **RAG:** “NovaCore backs up its critical systems every 6 hours.”

The answer is supported by the fictional record `NC-03` in `data/services.json`. Outputs can vary across model versions and runs.

## Limitations

This is a small prototype with a fixed question and one record per document. Retrieval is based on vector similarity, so the top result is not always the most relevant. The application does not implement document chunking, hybrid search, reranking, a web UI, or access controls. The prompt requests answers grounded in retrieved context, but this alone cannot guarantee factual correctness.

## License

No license is specified. All NovaCore service records are fictional and created for demonstration purposes.
