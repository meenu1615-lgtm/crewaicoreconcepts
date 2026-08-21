import asyncio
from dotenv import load_dotenv
from crewai import LLM, Agent, Crew, Task

load_dotenv()

# 1. Initialize LLM
llm = LLM(model="gpt-4o-mini")

# 2. Define Agent (fixed commas and variable typo)
agent = Agent(
    role="Helper",
    goal="Answer simply",
    backstory="You help beginners.",
    llm=llm,
    verbose=True,
)

# 3. Define Task
task = Task(
    description="Say one fun fact about bees.",
    expected_output="One fun fact.",
    agent=agent,
)

# 4. Form Crew
crew = Crew(
    agents=[agent],
    tasks=[task],
    verbose=True,
)

# 5. Async Execution Wrapper
async def main():
    result = await crew.kickoff_async()
    print("\nFINAL:", result)

if __name__ == "__main__":
    asyncio.run(main())