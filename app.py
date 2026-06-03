import streamlit as st

from ingest import ingest_document
from Cag_pipeline import ask_cag


st.set_page_config(
    page_title="CAG Chatbot with Pinecone + Groq",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 CAG Chatbot using Pinecone + Groq")

st.write(
    "This app uses Context-Augmented Generation. "
    "Each chunk is enriched by Groq before storing it in Pinecone."
)


if "doc_id" not in st.session_state:
    st.session_state.doc_id = None

if "file_name" not in st.session_state:
    st.session_state.file_name = None

if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.header("Upload Document")

    uploaded_file = st.file_uploader(
        "Upload PDF, DOCX, or TXT",
        type=["pdf", "docx", "txt"],
    )

    if uploaded_file:
        if st.button("Process Document"):
            with st.spinner("Processing document using CAG pipeline..."):
                try:
                    result = ingest_document(
                        file_name=uploaded_file.name,
                        file_bytes=uploaded_file.getvalue(),
                    )

                    st.session_state.doc_id = result["doc_id"]
                    st.session_state.file_name = result["file_name"]

                    st.success(result["message"])
                    st.write("File:", result["file_name"])
                    st.write("Doc ID:", result["doc_id"])
                    st.write("Chunks:", result["chunks"])

                except Exception as error:
                    st.error(f"Error: {error}")

    if st.session_state.doc_id:
        st.divider()
        st.subheader("Active Document")
        st.write("File:", st.session_state.file_name)
        st.write("Doc ID:", st.session_state.doc_id)

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


question = st.chat_input("Ask a question from the uploaded document...")

if question:
    if not st.session_state.doc_id:
        st.warning("Please upload and process a document first.")
    else:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching Pinecone and generating answer with Groq..."):
                try:
                    result = ask_cag(
                        question=question,
                        doc_id=st.session_state.doc_id,
                    )

                    answer = result["answer"]
                    st.write(answer)

                    with st.expander("View retrieved CAG chunks"):
                        for source in result["sources"]:
                            st.write("File:", source.get("file_name"))
                            st.write("Chunk Index:", source.get("chunk_index"))
                            st.write("Score:", source.get("score"))

                            st.markdown("**Groq Generated Chunk Context:**")
                            st.write(source.get("chunk_context"))

                            st.markdown("**Original Chunk:**")
                            st.write(source.get("chunk_text"))

                            st.divider()

                except Exception as error:
                    answer = f"Something went wrong: {error}"
                    st.error(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )