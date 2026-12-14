
import os

import requests
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from the project root .env file
load_dotenv()

# API configuration
API_URL = "http://127.0.0.1:8000/api/v1/query"
API_TOKEN = os.getenv("API_ACCESS_TOKEN")

# Page configuration
st.set_page_config(
    page_title="Clinical Decision Support RAG",
    page_icon="🩺",
    layout="wide"
)

# Application heading
st.title("🩺 Clinical Decision Support RAG")
st.caption("Ask questions using evidence retrieved from clinical drug labeling documents.")

st.divider()

# Question input
question = st.text_area(
    "Enter your clinical question",
    placeholder="Example: What are the contraindications of warfarin sodium?",
    height=100
)

# Submit question
if st.button("Submit Question", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    elif not API_TOKEN:
        st.error("API_ACCESS_TOKEN was not found. Check your .env file.")

    else:
        try:
            with st.spinner("Searching clinical evidence and generating an answer..."):

                response = requests.post(
                    API_URL,
                    headers={"X-API-Key": API_TOKEN},
                    json={"question": question},
                    timeout=180
                )

                response.raise_for_status()
                result = response.json()

            # Display answer
            st.subheader("Generated Answer")
            st.markdown(result["answer"])

            # Display retrieved sources
            st.subheader("Retrieved Sources")

            for source in result.get("sources", []):
                with st.expander(
                    f'{source["source_id"]} — {source.get("section_title", "Unknown section")}'
                ):
                    st.write("Document:", source.get("document_name"))
                    st.write("SET ID:", source.get("set_id"))
                    st.write("Version:", source.get("version_number"))
                    st.write("Section path:", source.get("section_path"))
                    st.write("Reranker score:", source.get("reranker_score"))

            # Display citation validation
            validation = result.get("citation_validation", {})

            st.subheader("Citation Validation")
            st.write("Status:", validation.get("status", "Not available"))

        except requests.exceptions.RequestException as error:
            st.error(f"Unable to communicate with the backend: {error}")

        except (KeyError, ValueError) as error:
            st.error(f"Unexpected API response: {error}")
