import os

from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import (
    SerperDevTool,
    DuckDuckGoSearchTool
)


def run_research(topic):

    # Connect to Groq
    llm = LLM(
        model="groq/openai/gpt-oss-120b",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3
    )

    # Create free web search tool
    search_tool = DuckDuckGoSearchTool()

    # Create one research agent
    researcher = Agent(
        role="AI Research Analyst",

        goal=(
            "Research the given topic using reliable "
            "web sources and produce a detailed report."
        ),

        backstory=(
            "You are an experienced research analyst. "
            "You collect information, understand complex "
            "topics, and explain findings in simple language."
        ),

        llm=llm,

        tools=[search_tool],

        verbose=True,

        allow_delegation=False
    )

    # Create research task
    research_task = Task(
        description="""
        Research the following topic:

        {topic}

        Instructions:

        1. Search the internet for relevant information.
        2. Identify important facts and developments.
        3. Use multiple relevant sources where possible.
        4. Explain the topic in simple language.
        5. Organize the research using headings.
        6. Include advantages and disadvantages where relevant.
        7. Provide a conclusion.
        8. Include source URLs when available.
        9. Never invent facts or references.

        Write a detailed and well-structured research report.
        """,

        expected_output="""
        A complete research report containing:

        - Introduction
        - Background
        - Main Findings
        - Detailed Explanation
        - Advantages and Disadvantages
        - Conclusion
        - References with URLs
        """,

        agent=researcher
    )

    # Create Crew
    crew = Crew(
        agents=[researcher],
        tasks=[research_task],
        process=Process.sequential,
        verbose=True
    )

    # Execute research
    result = crew.kickoff(
        inputs={"topic": topic}
    )

    return str(result)
