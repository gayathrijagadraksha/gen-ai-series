from dotenv import load_dotenv
load_dotenv


import os
os.getenv("GROQ_API_KEY")
os.getenv("Cohere_API_KEY")
os.getenv("LANGSMITH_API_KEY")


from langchain_groq import ChatGroq 
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper
from langgraph.checkpoint.memory import InMemorySaver



llm = ChatGroq(model = "Qwen/Qwen3.8-27B")
# res = llm.invoke("Hi, can you respond?")
search = GoogleSerperAPIWrapper()

# result = search.run("Latest AI news")
# print(result)

@tool  # Custom tool

def web_search(query: str) -> str:
    """Search the web for information."""
    return search.run

agent = create_agent(
    model = llm, 
    tools = [web_search],
    #checkpointer= InMemorySaver(),
    system_prompt="You are a helpful websearch assistant. Be concise and accurate.")

config = {"configurable": {"thread_id":1}}

result = agent.invoke(
    {"messages": [{"role": "user", "content": "what are interview questions for Gen AI"}]},
    config=config,
)

print(result["messages"][-1].content)