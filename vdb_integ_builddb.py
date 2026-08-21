from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

facts = [
    "Blue shoe was founded in 2019.",
    "We sell eco-friendly shoes made from recycled plastic.",
    "our shoes come in red,blue and green.",
]

# Initialize the Hugging Face embedding model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create the FAISS vector database from text strings
faiss_db = FAISS.from_texts(facts, embeddings)

print("FAISS database built (running locally)!")