import asyncio
from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Task

load_dotenv()

# 1. Initialize LLM
llm = LLM(model="gpt-4o-mini")

# 2. Define Agent
writer = Agent(
    role="writer",
    goal="write a short message",
    backstory="you write friendly messages.",
    llm=llm,
    verbose=True,
)

# 3. Define Task with Human Input enabled
task = Task(
    description="write a one line thank-you message to a customer.",
    expected_output="A one-line thank you message.",
    agent=writer,
    human_input=True,
)

# 4. Initialize Crew
crew = Crew(
    agents=[writer],
    tasks=[task],
    verbose=True,
)

# 5. Async Execution
async def main():
    result = await crew.kickoff_async()
    print("\n--- Final Output ---")
    print(result)

if __name__ == "__main__":
    asyncio.run(main())