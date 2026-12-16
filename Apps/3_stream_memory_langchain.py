from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_community.utilities import GoogleSerperAPIWrapper
import streamlit as st

llm = ChatGroq(model = "Qwen/Qwen3.8-27B", temperature = 0.8, streaming= True)
search = GoogleSerperAPIWrapper()
tools=[search.run]

st.title("This is chat_bot with memory")
st.subheader("Ask me")

if "memory" not in st.session_state:
    st.session_state.memory= MemorySaver()

if "history" not in st.session_state:
    st.session_state.history = []

for message in st.session_state.history:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)

agent = create_agent(
    model = llm,
    tools = tools,
    checkpointer= st.session_state.memory,
    system_prompt= ("you are a Ai agent and can search in google"))

print(st.session_state.memory)



query = st.chat_input("Ask me anything")

if query:
    st.chat_message("user").markdown(query)
    st.session_state.history.append({"role":"user","content":query})
    response= agent.stream( 
    {"messages":[{"role":"user", "content":query}]},
    {"configurable": {"thread_id": "1"}},
    stream_mode = "messages")
    
    answer = ""
    ai_container = st.chat_message("assistant")
    with ai_container:
     placeholder = st.empty()

     for chunk in response:
        answer = answer + chunk[0].content
        placeholder.write(answer)
    st.session_state.history.append({"role":"Ai","content":answer})





