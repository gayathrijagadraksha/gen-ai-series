from dotenv import load_dotenv
load_dotenv()


from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma 
from langchain_core.prompts import PromptTemplate

llm = ChatGroq(model = "Qwen/Qwen3.8-27B")
system_prompt =  PromptTemplate.from_template("""Read the context carefully and extract the exact answer.
                                                    Context:{context}
                                                    Question:{question}

                                                    Return only the specific answer.
                                                    Do not repeat the full context.
                                                    Do not provide extra information.

""")

##Document load

loader = PyPDFLoader("./data/TTD.pdf")
docs = loader.load()


splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
split_data = splitter.split_documents(docs)
# print(len(split_data))

# for chunk in split_data:
#     print(chunk.page_content)

##Vector Embedding

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

##Vector db

vector_store = Chroma.from_documents(
    documents=split_data,
    embedding= embeddings,
    persist_directory= "vectordb"
)

# ##similarity search


def Rag_chatbot(query : str) -> dict:
    data = vector_store.similarity_search(query=query, k = 3)
    context = ""
    for doc in data:
       
        context += doc.page_content + "\n\n"
    return {
       "context" : context,
       "question" : query
    }

history = []
while True:
    query = input("user:").strip()
    if query in ("exit", "quit"):
         print("okay, Have a good day")
         break

    result = Rag_chatbot(query)

    final_prompt = system_prompt.invoke({
    "context": result["context"],
    "question": result["question"]
    })

    history.append({"role":"user", "content":query})
    res = llm.invoke(final_prompt)
    history.append({"role":"assistant", "content":res.content})
    print(res.content)


