from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_groq import ChatGroq
import streamlit as st



##data in st session

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store =None


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)

def process_document(path):
    ##Loading file

    loader = PyPDFDirectoryLoader(path)
    docs = loader.load()
    print("1 PDF Loading")
    print("2 PDF Loaded", len(docs))


    ##splitting into chunks

    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
    chunks = splitter.split_documents(docs)
    print("3 Chunking")

    ##vector embedding

    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    print("4 Embedding Model")

    ##storing into vector_db:

    vector_store = InMemoryVectorStore.from_documents(
        documents= chunks,
        embedding= embedding
    )
    print("5 Vector Store")

    ##chat model

    llm = ChatGroq(model = "Qwen/Qwen3.8-27B")
    system_prompt = ( """You are a helpful assistant that answers question using retrieved context.
                    Always use the 'agentic' tool for questions requireing external knowledge. If you dont know, convey politely that 'I dont know'"""
    )

    ##defining tool:

    @tool

    def retreiver_tool(query: str):
        """
        This tool is used to retreive data based on similarity search from vector store
    """
        data = vector_store.similarity_search(query=query, k = 3)

        context = ""

        for doc in data:
            context += doc.page_content +"\n"

        return context
    print("6 Agent Creation")

    ## agent creation:

    memory = InMemorySaver()

    agent = create_agent(
        model= llm,
        tools=[retreiver_tool],
        system_prompt= system_prompt,
        checkpointer= memory
    )
    
    print("7 Completed")


#Upload Ui:

if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label = "Select PDF Files", type=["pdf"], accept_multiple_files = True)
    if uploaded:
        with st.spinner("processing.."):
            path = "./doc_files/"
            for file in uploaded:
                with open(path + file.name, "wb") as f:
                    f.write(file.getvalue())

            process_document(path)
            st.write("PROCESS DONE")
            st.rerun()
            



#Chat Ui:


if st.session_state.document_uploaded and st.session_state.agent:
 query = st.chat_input("Ask anything..")
 if query:
    st.chat_message("user").markdown(query)
    st.session_state.messages.append({"role":"user","content":query})
    response= st.session_state.agent.invoke( 
    {"messages":[{"role":"user", "content":query}]},
    {"configurable": {"thread_id": "1"}}
    )
    answer = response["messages"][-1].content
    st.chat_message("Ai").markdown(answer)
    

    st.session_state.messages.append({"role":"Ai","content":answer})





