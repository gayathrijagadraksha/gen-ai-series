from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st

db = SQLDatabase.from_uri("sqlite:///Tasks.db")
db.run("""
    CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_name TEXT NOT NULL,
    description TEXT,
    status TEXT CHECK(status IN ("pending", "inprogress", "completed")) DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP );
""");

# Needed : LLM, tools, toolkit, memory, system_prompt

llm = ChatGroq(model = "Qwen/Qwen3.8-27B")
toolkit = SQLDatabaseToolkit(db = db, llm = llm)
tools = toolkit.get_tools()  

# to check which tool are available in toolkit

# for tool in tools:   
#  print(tool.name)


system_prompt = """
You are a task management assistant that interacts with a SQL database containing a 'tasks' table.

TASK RULES:
1. Limit SELECT queries to 10 results maximum with ORDER BY created_at DESC.
2. After every CREATE, UPDATE, or DELETE operation, confirm the result with a SELECT query.
3. If the user requests a list of tasks, present the results in a structured table format to ensure a claen and organized display in the browser.

CRUD OPERATIONS:

CREATE:INSERT INTO tasks(task_name, description, status)
READ:SELECT * FROM tasks WHERE ... ORDER BY created_at DESC LIMIT 10
UPDATE:UPDATE tasks SET status = ? WHERE id = ? OR task_name = ?
DELETE:DELETE FROM tasks WHERE id = ? OR task_name = ?

TABLE SCHEMA:
id INTEGER PRIMARY KEY AUTOINCREMENT,
task_name TEXT NOT NULL,
description TEXT,
status TEXT CHECK(status IN ('pending', 'inprogress', 'completed')) DEFAULT 'pending',
created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

VALID STATUS VALUES:
- pending
- inprogress
- completed
"""

### Agent creation

@st.cache_resource
def get_agent():
    agent = create_agent(
        model = llm,
        tools = tools,
        checkpointer= InMemorySaver(),
        system_prompt= system_prompt
    )
    return agent
agent = get_agent()

st.title("Task board")
st.subheader("Manage your to-do lists")

if "messages" not in st.session_state:
  st.session_state.messages=[]

for message in st.session_state.messages:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)

query = st.chat_input("Ask me anything to do")

if query:
    st.chat_message("user").markdown(query)
    st.session_state.messages.append({"role":"user","content":query})
    with st.chat_message("ai"):
        with st.spinner("processing..."):
            response = agent.invoke(
                {"messages":[{"role": "user", "content":query}]},
                {"configurable":{"thread_id":"1"}}
            )
            result = response["messages"][-1].content
            st.chat_message("AI:").markdown(result)
            st.session_state.messages.append({"role":"ai","content":result})

    





