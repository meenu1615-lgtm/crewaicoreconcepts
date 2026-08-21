import asyncio
from dotenv import load_dotenv
from crewai import LLM, Agent, Crew, Task

load_dotenv()

# 1. Setup Agent and Task
llm = LLM(model="gpt-4o-mini")

agent = Agent(
    role="Helper",
    goal="Answer simply",
    backstory="You help beginners.",
    llm=llm,
)

task = Task(
    description="Say one fun fact about bees.",
    expected_output="One fun fact.",
    agent=agent,
)

crew = Crew(agents=[agent], tasks=[task])

# 2. Run and Read Outputs
async def main():
    result = await crew.kickoff_async()

    # A. Raw text output (Clean string)
    print("--- 1. Raw Text Output ---")
    print(result.raw)

    # B. Token usage / Metrics
    print("\n--- 2. Token Usage ---")
    print(result.token_usage)

    # C. Inspect individual task outputs
    print("\n--- 3. Individual Task Outputs ---")
    for idx, task_output in enumerate(result.tasks_output, start=1):
        print(f"Task {idx} description: {task_output.description}")
        print(f"Task {idx} result: {task_output.raw}")

    # D. Convert whole result to Python dict or JSON string
    print("\n--- 4. As Dictionary ---")
    print(result.to_dict())

if __name__ == "__main__":
    asyncio.run(main())