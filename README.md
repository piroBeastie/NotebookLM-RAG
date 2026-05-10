# NotebookRAG

A RAG-powered document Q&A application — upload a PDF and have a conversation with it.

## How It Works

1. **Upload** — User uploads a PDF file
2. **Chunking** — PDF is split into page-level chunks using LangChain's PDFLoader (each page = one chunk)
3. **Embedding** — Chunks are embedded using OpenAI's `text-embedding-3-large` model
4. **Storage** — Embeddings are stored in Qdrant vector database
5. **Retrieval** — User's question is embedded and the top 3 most relevant chunks are retrieved
6. **Generation** — GPT-4.1-mini generates an answer grounded only in the retrieved context

## Chunking Strategy

**Page-level chunking** — Each page of the PDF becomes one chunk. This preserves the document's natural structure and keeps context intact within each page, making it easy to cite sources by page number.

## Setup

### Prerequisites
- Node.js 18+
- Qdrant running (local or cloud)
- OpenAI API key

### Install

```bash
npm install
```

### Environment Variables

Create a `.env` file:

```
OPENAI_API_KEY=your_key_here
QDRANT_URL=http://localhost:6333
```

### Run Qdrant (Docker)

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### Start the App

```bash
npm start
```

Open http://localhost:3000

## Tech Stack

- **Backend**: Express.js
- **Embeddings**: OpenAI text-embedding-3-large
- **Vector DB**: Qdrant
- **LLM**: GPT-4.1-mini
- **Frontend**: Vanilla HTML/CSS/JS
