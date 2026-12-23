import os
import streamlit as st

from src.research_agent import run_research


# Page configuration
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔍",
    layout="wide"
)


# Application title
st.title("🔍 AI Research Agent")

st.write(
    "Enter a research topic and let AI research it for you."
)


# Get Groq API key from Streamlit secrets
try:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

except (KeyError, FileNotFoundError):
    st.error(
        "Groq API key is missing. "
        "Please configure it in Streamlit Secrets."
    )
    st.stop()


# User input
topic = st.text_area(
    "Enter your research topic",
    placeholder="Example: Artificial Intelligence in Healthcare",
    height=120
)


# Research button
if st.button("Start Research", type="primary"):

    if not topic.strip():

        st.warning("Please enter a research topic.")

    else:

        with st.spinner(
            "AI Research Agent is researching your topic..."
        ):

            try:

                result = run_research(topic)

                st.success("Research completed!")

                st.markdown("## 📄 Research Report")

                st.markdown(result)

                # Download research report
                st.download_button(
                    label="Download Research Report",
                    data=result,
                    file_name="research_report.md",
                    mime="text/markdown"
                )

            except Exception as e:

                st.error(
                    f"Something went wrong: {str(e)}"
                )


# Footer
st.divider()

st.caption(
    "Built with CrewAI, Groq, DuckDuckGo and Streamlit."
)
