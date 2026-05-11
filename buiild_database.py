from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
# 1. Create a list of your exact file paths
pdf_paths = [
    "docs/IS4326.pdf", 
    "docs/IS13828.pdf"
]

all_pages = [] # We will dump all pages from both PDFs in here!

print("📚 Loading multiple PDFs...")
for path in pdf_paths:
    print(f"Reading {path}...")
    loader = PyPDFLoader(path)
    pages = loader.load()
    all_pages.extend(pages) # Add these pages to our master list

print(f"Awesome! Loaded a total of {len(all_pages)} pages across all documents. 📖")

# 2. Chop the text into small chunks (The rest of your script stays the same!)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200 
)
chunks = text_splitter.split_documents(all_pages)
print(f"Chopped the document into {len(chunks)} bite-sized chunks! 🍪")
print(f"Here is a sneak peek of the first chunk:\n---")
print(chunks[0].page_content)

print("⏳ Converting text into numbers (Embeddings) and saving to database...")

# 1. Choose a free, local embedding model
# This downloads a tiny, smart AI model to your computer that turns text into math!
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 2. Create the Vector Database!
# We feed it your chunks, the embedding model, and tell it where to save the folder.
db = Chroma.from_documents(
    documents=chunks, 
    embedding=embeddings, 
    persist_directory="./my_local_database" # It will create this folder!
)

print("✅ Database built and saved successfully! 🗄️")

# 3. Let's test the search! 🔍
# Since your PDF had names and addresses, let's try to search for one!
query = "What addresses or locations are mentioned?"
print(f"\n🤖 Searching the database for: '{query}'")

search_results = db.similarity_search(query, k=2) # k=2 means give me the top 2 best chunks

print("\n🎯 TOP RESULTS FOUND:")
for i, result in enumerate(search_results):
    print(f"\n--- Result {i+1} ---")
    print(result.page_content)