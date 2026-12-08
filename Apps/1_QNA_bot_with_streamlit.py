import os
from langchain_groq import ChatGroq
import streamlit as st
from dotenv import load_dotenv 

llm = ChatGroq(model = "Qwen/Qwen3.8-27B")


st.title("Ask Me")
st.markdown("Hi Buddy! I am simple QnA chatbot. Ask me anything")

if "messages" not in st.session_state:
   st.session_state.messages =[]

for message in st.session_state.messages:
   role = message["role"]
   content = message["content"]
   st.chat_message(role).markdown(content)


query = st.chat_input("Type here....")


if query:
   
   st.chat_message("user").markdown(query)
   st.session_state.messages.append({"role":"user", "content": query})
   res = llm.invoke(st.session_state.messages)
   st.chat_message("chatbot").markdown(res.content)
   st.session_state.messages.append({"role":"ai", "content": res.content})


###General logic:

# while True:
#     query = input("user:")
#     if query.lower() in ["quit", "Bye"]:
#         print("Have a Good day")
#         break
#     res = llm.invoke(query)
#     print("AI:", res.content)

