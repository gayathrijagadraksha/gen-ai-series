from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph,START,END
from typing import TypedDict
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from pydantic import BaseModel
from typing import Annotated
from langgraph.checkpoint.memory import InMemorySaver

class Langraph_QnA(BaseModel):
    messages : Annotated[list, add_messages]

llm = ChatGroq(model = "Qwen/Qwen3.8-27B")

def chatbot(state: Langraph_QnA) -> Langraph_QnA: 
    res = llm.invoke(state.messages)
    state.messages = [res]
    return state

memory = InMemorySaver()

graph_builder = StateGraph(Langraph_QnA)

graph_builder.add_node("LLM", chatbot)
graph_builder.add_edge(START, "LLM")
graph_builder.add_edge("LLM", END)

graph = graph_builder.compile(checkpointer=memory)

config= {"configurable":{"thread_id":"1"}}

while True:

    query = input("user:")
    if query.lower() in ["exit", "bye", "quit"]:
        print("Ok, Have a Good day!")
        break
    
    res = graph.invoke(
        {"messages":[{"role": "user", "content": query}]},
        config
    )

    Answer = res["messages"][-1].content
    print("AI:", Answer)
    