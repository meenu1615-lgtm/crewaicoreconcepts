import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Source data
facts = [
    "Blue shoe was founded in 2019.",
    "We sell eco-friendly shoes made from recycled plastic.",
    "our shoes come in red,blue and green.",
]

# 2. Embedding model and Vector DB setup
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
faiss_db = FAISS.from_texts(facts, embeddings)
print("FAISS database built (running locally)!\n")

# 3. Semantic search (search by meaning)
query = "what colors are available?"
results = faiss_db.similarity_search(query, k=1)

# 4. Display the top result
print("Query:", query)
print("Best match:", results[0].page_content)