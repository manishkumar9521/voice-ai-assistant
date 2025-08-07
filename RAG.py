from pathlib import Path
import os

# Step 1: Load all .md files from subfolders
knowledge_base_path = Path("knowledge-base")
md_files = list(knowledge_base_path.rglob("*.md"))

documents = []
for file in md_files:
    try:
        content = file.read_text(encoding="utf-8")
        documents.append({"content": content, "source": str(file)})
    except Exception as e:
        print(f"Error reading {file}: {e}")


# Configure chunk size and overlap
from langchain.text_splitter import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)

# Create chunks
docs_with_chunks = []
for doc in documents:
    splits = text_splitter.create_documents([doc["content"]], metadatas=[{"source": doc["source"]}])
    docs_with_chunks.extend(splits)

# Create embeddings
from langchain_huggingface import HuggingFaceEmbeddings
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Save to local Chroma DB
from langchain_community.vectorstores import Chroma
if not os.path.exists("./chroma_db/index"):
    vectordb = Chroma.from_documents(documents=docs_with_chunks, embedding=embedding, persist_directory="./chroma_db")
else:
    vectordb = Chroma(persist_directory="./chroma_db", embedding_function=embedding)

# Retrieve relevant chunks
query = "who is Avery Lancaster?"
retrieved_docs = vectordb.similarity_search(query, k=10)

context = "\n".join([doc.page_content for doc in retrieved_docs])
prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

# Get results from ollama API
import requests
url = "http://127.0.0.1:11434/api/chat"
headers = {"Content-Type": "application/json"}

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant. Answer the user's question using only the provided context. If the answer is not in the context, say so."
    },
    {
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {query}"
    }
]

payload = {
    "model": "llama3.2",    # replace with your actual model name
    "messages": messages,
    "stream": False
}

try:
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()

    data = response.json()
    assistant_msg = data.get("message", {}).get("content")
    print("Assistant:", assistant_msg)

except requests.exceptions.RequestException as e:
    print("Request failed:", e)
except ValueError:
    print("Failed to decode JSON:", response.text)
