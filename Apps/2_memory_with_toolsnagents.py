from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_community.utilities import GoogleSerperAPIWrapper
from langgraph.checkpoint.memory import InMemorySaver


llm = ChatGroq(model = "Qwen/Qwen3.8-27B")
search = GoogleSerperAPIWrapper()

@tool

def Search_tool(query:str) -> str :
    """Search the web for information."""
    return search.run

##Agent

agent = create_agent(
    model = llm,
    tools = [Search_tool],
    system_prompt= "You are a helpful websearch assistant. Be concise and accurate.",
    checkpointer=InMemorySaver()
)

config = {"configurable": {"thread_id": 1}}
while True:
    query = input("user:")
    if query.lower() in ["quit", "Bye"]:
        print("Have a Good day")
        break
    result = agent.invoke({"messages": [{"role": "user", "content": query}]}, config=config)
    Answer = result["messages"][-1].content
    print("AI:", Answer)
