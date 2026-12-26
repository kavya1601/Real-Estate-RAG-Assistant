import streamlit as st
from rag import process_urls,generate_answer

st.title("Real estate RAG Research tool")

url1 = st.sidebar.text_input("URL1")
url2 = st.sidebar.text_input("URL2")
url3 = st.sidebar.text_input("URL3")
placeholder = st.empty()

process_button = st.sidebar.button("Process URl's")
if process_button:
    urls = [url for url in (url1,url2,url3) if url is not '']
    if len(urls) == 0:
        st.write("No URLs found...please provide valid URLs")
    else:
        for status in process_urls(urls):
            placeholder.text(status)

query = placeholder.text_input("Enter your Query")
if query:
    with st.spinner("Generating answer..."):
        answer,sources = generate_answer(query)
        st.header("Answer")
        st.write(answer)
        if sources:
            st.subheader("Sources")
            st.write(sources)
