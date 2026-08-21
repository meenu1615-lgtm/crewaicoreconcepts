import asyncio
from dotenv import load_dotenv
from crewai import LLM, Agent, Crew, Process, Task

load_dotenv()

# 1. Initialize LLM
llm = LLM(model="gpt-4o-mini")

# 2. Define Agents
researcher = Agent(
    role="Researcher",
    goal="Find key points about a given topic.",
    backstory="You are skilled at gathering clear and factual information.",
    llm=llm,
    verbose=True,
)

writer = Agent(
    role="Report Writer",
    goal="Synthesize researched facts into a concise summary.",
    backstory="You are an expert at turning raw data into clear reports.",
    llm=llm,
    verbose=True,
)

# 3. Define Tasks
topic = "the benefits of drinking water"

research_task = Task(
    description=f"Find 3 key points about {topic}.",
    expected_output="3 short bullet points outlining key health benefits.",
    agent=researcher,
)

write_task = Task(
    description="Use the research points to write a short 5-sentence report.",
    expected_output="A clean 5-sentence summary report.",
    agent=writer,
    context=[research_task],
)

# 4. Initialize Crew
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
    verbose=True,
)

# 5. Asynchronous Execution
async def main():
    result = await crew.kickoff_async()
    print("\n--- Final Report Output ---")
    print(result)

if __name__ == "__main__":
    asyncio.run(main())