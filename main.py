import os
import streamlit as st
import time
import asyncio
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import WebBaseLoader      
from langchain_community.vectorstores import Chroma     

from dotenv import load_dotenv
load_dotenv() 

if "chroma_db" not in st.session_state:
    st.session_state["chroma_db"] = None

try:
    asyncio.get_running_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
  

st.title("News Research Tool")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

urls = [u for u in urls if u.strip()]

process_url_clicked = st.sidebar.button("Process URLs")

main_placeholder = st.empty()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-preview-05-20", google_api_key=os.getenv("GOOGLE_API_KEY"))
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=os.getenv("GOOGLE_API_KEY"))

chroma_db = None

if process_url_clicked:
    if not urls:
        st.warning("Please enter at least one valid URL.")
    else:
        loader = WebBaseLoader(urls)
        main_placeholder.text("Data Loading...Started...")
        data = loader.load()
        if not data:
            st.error("No data loaded from URLs.")
        else:
            text_splitter = RecursiveCharacterTextSplitter(
                separators=['\n\n', '\n', '.', ','],
                chunk_size=1000
            )
            main_placeholder.text("Text Splitter...Started...")
            docs = text_splitter.split_documents(data)
            if not docs:
                st.error("No documents created after text splitting.")
            else:
                chroma_db = Chroma.from_documents(docs, embeddings)
                st.session_state["chroma_db"] = chroma_db   
                main_placeholder.text("In-memory Chroma VectorDB Built...")
                time.sleep(2)
                st.success("You can now ask questions below!")

query = main_placeholder.text_input("Question: ")
if query:
    if st.session_state["chroma_db"] is None:
        st.warning("You need to process URLs and build the vector database first!")
    else:
        chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=st.session_state["chroma_db"].as_retriever())
        result = chain({"question": query}, return_only_outputs=True)
        st.header("Answer")
        st.write(result["answer"])
        sources = result.get("sources", "")
        if sources:
            st.subheader("Sources:")
            sources_list = sources.split("\n")
            for source in sources_list:
                st.write(source)