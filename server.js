import "dotenv/config";
import express from "express";
import multer from "multer";
import path from "path";
import fs from "fs";
import { fileURLToPath } from "url";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { CSVLoader } from "@langchain/community/document_loaders/fs/csv";
import { TextLoader } from "langchain/document_loaders/fs/text";
import { QdrantVectorStore } from "@langchain/qdrant";
import { GoogleGenerativeAI } from "@google/generative-ai";
import { v4 as uuidv4 } from "uuid";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
const PORT = process.env.PORT || 3000;

const uploadsDir = path.join(process.env.VERCEL ? "/tmp" : __dirname, "uploads");
if (!fs.existsSync(uploadsDir)) fs.mkdirSync(uploadsDir, { recursive: true });

const upload = multer({ dest: uploadsDir });

app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));

const QDRANT_URL = process.env.QDRANT_URL || "http://localhost:6333";
const QDRANT_API_KEY = process.env.QDRANT_API_KEY || "";

const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

// Custom embeddings class using Gemini REST API directly
class GeminiEmbeddings {
  constructor(apiKey) {
    this.apiKey = apiKey;
    this.model = "gemini-embedding-001";
  }

  async _embed(text) {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${this.model}:embedContent?key=${this.apiKey}`;
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: `models/${this.model}`, content: { parts: [{ text }] } }),
    });
    if (!res.ok) throw new Error(`Embedding failed: ${res.status} ${await res.text()}`);
    const data = await res.json();
    return data.embedding.values;
  }

  async embedDocuments(texts) {
    const results = [];
    for (const text of texts) {
      results.push(await this._embed(text));
    }
    return results;
  }

  async embedQuery(text) {
    return this._embed(text);
  }
}

const embeddings = new GeminiEmbeddings(process.env.GEMINI_API_KEY);

// Upload and index a document
app.post("/api/upload", upload.single("file"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });

    const collectionName = `doc-${uuidv4()}`;
    const filePath = req.file.path;

    const ext = path.extname(req.file.originalname).toLowerCase();
    let loader;
    if (ext === ".pdf") loader = new PDFLoader(filePath);
    else if (ext === ".csv") loader = new CSVLoader(filePath);
    else if (ext === ".txt") loader = new TextLoader(filePath);
    else {
      fs.unlinkSync(filePath);
      return res.status(400).json({ error: "Unsupported file type. Upload PDF, TXT, or CSV." });
    }
    const docs = await loader.load();

    await QdrantVectorStore.fromDocuments(docs, embeddings, {
      url: QDRANT_URL,
      apiKey: QDRANT_API_KEY,
      collectionName,
    });

    fs.unlinkSync(filePath);

    res.json({
      collectionName,
      fileName: req.file.originalname,
      totalChunks: docs.length,
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to process document" });
  }
});

// Chat with a document
app.post("/api/chat", async (req, res) => {
  try {
    const { query, collectionName, totalPages } = req.body;
    if (!query || !collectionName) {
      return res.status(400).json({ error: "Missing query or collectionName" });
    }

    const vectorStore = await QdrantVectorStore.fromExistingCollection(embeddings, {
      url: QDRANT_URL,
      apiKey: QDRANT_API_KEY,
      collectionName,
    });

    const retriever = vectorStore.asRetriever({ k: 5 });
    const searchedChunks = await retriever.invoke(query);

    const model = genAI.getGenerativeModel({ model: "gemini-2.5-flash-lite" });

    const prompt = `You are an AI Assistant who answers questions based only on the provided document context. The document has ${totalPages || "unknown number of"} total pages. Each chunk includes content and page number metadata.

Rules:
- Only answer based on the provided context.
- If the answer is not in the context, say exactly: "I couldn't find that information in the document." and nothing else.
- Do NOT cite page numbers in your answer text. Page references are handled separately.
- For questions about the document structure (like total pages), use the metadata provided.

Context: ${JSON.stringify(searchedChunks)}

User Question: ${query}`;

    const result = await model.generateContent(prompt);
    const answer = result.response.text();

    const notFound = answer.toLowerCase().includes("couldn't find that information");

    res.json({
      answer,
      sources: notFound ? [] : searchedChunks.map((chunk) => ({
        page: chunk.metadata?.loc?.pageNumber,
        preview: chunk.pageContent.substring(0, 150) + "...",
      })),
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to generate answer" });
  }
});

if (!process.env.VERCEL) {
  app.listen(PORT, () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

export default app;
