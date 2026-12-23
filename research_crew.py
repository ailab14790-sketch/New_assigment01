```python
import os

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from ddgs import DDGS


# Input format for our search tool
class SearchInput(BaseModel):
    query: str = Field(
        description="The topic or question to search on the internet"
    )


# Custom DuckDuckGo search tool
class DuckDuckGoTool(BaseTool):

    name: str = "DuckDuckGo Search"

    description: str = (
        "Search the internet using DuckDuckGo "
        "and return relevant search results with URLs."
    )

    args_schema: type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:

        try:
            results = DDGS().text(
                query,
                max_results=5,
                backend="duckduckgo"
            )

            if not results:
                return "No search results found."

            formatted_results = []

            for result in results:

                formatted_results.append(
                    f"""
                    Title: {result.get('title', 'N/A')}

                    URL: {result.get('href', 'N/A')}

                    Description: {result.get('body', 'N/A')}
                    """
                )

            return "\n".join(formatted_results)

        except Exception as e:
            return f"Search error: {str(e)}"


def run_research(topic):

    # Check Gemini API key
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    # Initialize Google Gemini LLM
    llm = LLM(
        model="gemini/gemini-2.5-flash",
        api_key=api_key,
        temperature=0.3
    )

    # Initialize DuckDuckGo search tool
    search_tool = DuckDuckGoTool()

    # Create a single research agent
    researcher = Agent(

        role="Professional AI Research Analyst",

        goal=(
            "Research the user's topic using web search "
            "and produce an accurate, informative report."
        ),

        backstory=(
            "You are an experienced research analyst. "
            "You specialize in finding useful information, "
            "analyzing research findings, and explaining "
            "complex topics in simple language."
        ),

        llm=llm,

        tools=[search_tool],

        verbose=False,

        allow_delegation=False,

        max_iter=8

    )

    # Define research task
    research_task = Task(

        description="""
        Research this topic:

        {topic}

        Follow these instructions:

        1. Search the internet using DuckDuckGo.
        2. Search for relevant and reliable information.
        3. Analyze the collected search results.
        4. Explain the topic in detail.
        5. Use simple and understandable language.
        6. Include important facts and findings.
        7. Discuss advantages and disadvantages where relevant.
        8. Organize the report using clear headings.
        9. Provide a conclusion.
        10. Include source URLs from actual search results.

        Important:
        - Do not invent information.
        - Do not invent source URLs.
        - Clearly mention when information is uncertain.
        - Distinguish current information from older findings.
        """,

        expected_output="""
        A detailed research report with these sections:

        1. Introduction
        2. Background
        3. Main Research Findings
        4. Detailed Explanation
        5. Advantages and Disadvantages
        6. Conclusion
        7. References and Source URLs
        """,

        agent=researcher

    )

    # Create a single-agent crew
    crew = Crew(

        agents=[researcher],

        tasks=[research_task],

        process=Process.sequential,

        verbose=False

    )

    # Execute research
    result = crew.kickoff(
        inputs={"topic": topic}
    )

    return result.raw
```
