from dotenv import load_dotenv
from crewai import LLM, Agent, Crew, Task

load_dotenv()

# 1. Initialize LLM
llm = LLM(model="gpt-4o-mini")

# 2. Define Researcher Agent
researcher = Agent(
    role="Researcher",
    goal="Find the most important facts about a topic.",
    backstory="You are an expert researcher skilled at finding clear, verifiable facts.",
    llm=llm,
    verbose=True,
)

# 3. Define Writer Agent
writer = Agent(
    role="Report Writer",
    goal="Write a short, simple report.",
    backstory="You turn complex research facts into easy-to-read reports.",
    llm=llm,
    verbose=True,
)

print("Two agents ready!")