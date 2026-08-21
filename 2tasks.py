import os
from dotenv import load_dotenv
from crewai import LLM, Agent, Crew, Process, Task

load_dotenv()

# 1. Initialize LLM
llm = LLM(model="gpt-4o-mini")

# 2. Define Agents
researcher = Agent(
    role="Researcher",
    goal="Find the most important facts about a topic.",
    backstory="You are an expert researcher skilled at finding clear, verifiable facts.",
    llm=llm,
    verbose=True,
)

writer = Agent(
    role="Report Writer",
    goal="Write a short, simple report.",
    backstory="You turn complex research facts into easy-to-read reports.",
    llm=llm,
    verbose=True,
)

# 3. Define Tasks
topic = "the benefits of drinking water"

research_task = Task(
    description=f"Find 3 key points about {topic}.",
    expected_output="3 short bullet points highlighting the main benefits.",
    agent=researcher,
)

write_task = Task(
    description="Use the research points to write a short 5-sentence summary report.",
    expected_output="A concise 5-sentence report based on the research findings.",
    agent=writer,
    context=[research_task],
)

print("Tasks Ready!")

# 4. Form Crew and Execute Sequentially
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    result = crew.kickoff()
    print("\n--- Final Report ---")
    print(result)