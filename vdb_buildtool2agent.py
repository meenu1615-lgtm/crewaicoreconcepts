import asyncio
import warnings
from dotenv import load_dotenv

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

load_dotenv()

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Initialize FAISS vector database
facts = [
    "Blue shoe was founded in 2019.",
    "We sell eco-friendly shoes made from recycled plastic.",
    "our shoes come in red,blue and green.",
]

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
faiss_db = FAISS.from_texts(facts, embeddings)

# 2. Define CrewAI Tool
@tool("FAISS Search")
def search_facts(question: str) -> str:
    """Search company facts and return the best matching fact."""
    hits = faiss_db.similarity_search(question, k=1)
    if hits:
        return hits[0].page_content
    return "No matching facts found."

# 3. Configure LLM and Agent
llm = LLM(model="gpt-4o-mini")

agent = Agent(
    role="Company Helper",
    goal="Answer questions accurately using the FAISS search tool.",
    backstory="You are a helpful assistant who always searches company facts before providing an answer.",
    tools=[search_facts],
    llm=llm,
    verbose=True,
)

# 4. Define Task
task = Task(
    description="What colors do our shoes come in?",
    expected_output="A concise list of available shoe colors based on company facts.",
    agent=agent,
)

# 5. Build Crew
crew = Crew(
    agents=[agent],
    tasks=[task],
    verbose=True,
)

# 6. Execute Asynchronously
async def main():
    result = await crew.kickoff_async()
    print("\n--- Final Result ---")
    print(result)

if __name__ == "__main__":
    asyncio.run(main())