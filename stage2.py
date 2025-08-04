import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from crewai_tools import PDFSearchTool

load_dotenv()

os.environ['OPENAI_API_KEY'] = os.getenv("OPENAI_API_KEY")

llm = LLM(model='gpt-4o-mini')

pdf_rag_tool = PDFSearchTool(pdf='codeprolk.pdf')

researcher = Agent(
    role = "Information Research Assistant",
    goal = "Extract relevant information from documents to support user query: {query}.",
    backstory = "You are skilled at analyzing documents and finding key insights quikly.",
    tools = [pdf_rag_tool],
)

writer = Agent(
    role = "Content Generation Assistant",
    goal = "Create clear, engaging and well-structured written related to query: {query}.",
    backstory = "You are about turning ideas and facts into compelling, easy-to-read content.",
    tools = [],
)

research_task = Task(
    description = "Analyze the provided documents and extract key facts, statistics, and insights of the documents.",
    expected_output = "A structured list or summary of important findings, organized into clear.",
    agent = researcher
)

writer_task = Task(
    description = "Use the extracted research findings to create a well-written report.",
    expected_output = "A polished, three section report in markdown format with an introduction.",
    output_file = 'report.md',
    agent = writer
)

crew = Crew(
    agents = [researcher, writer],
    tasks = [research_task, writer_task],
    verbose = True
)

result = crew.kickoff(inputs={'query': 'what is codeprolk?'})