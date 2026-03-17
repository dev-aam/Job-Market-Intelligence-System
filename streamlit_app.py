"""Simple Streamlit UI for interactive job skill trend analysis."""

from pathlib import Path

import streamlit as st

from src.job_skill_analyzer import JobSkillAnalyzer

st.set_page_config(page_title="Job Skill Trends", layout="wide")
st.title("📈 Job Skill Trend Analyzer")
st.write("Upload a job postings CSV and discover trending technical skills for a target role.")

with st.sidebar:
    st.header("Inputs")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    role = st.text_input("Role keyword", value="AI Engineer")
    top_n = st.slider("Top N terms", min_value=5, max_value=30, value=20)
    run_btn = st.button("Run analysis")

if run_btn:
    if uploaded_file is None:
        st.error("Please upload a CSV file.")
    else:
        analyzer = JobSkillAnalyzer()
        outputs_dir = Path("outputs")
        outputs_dir.mkdir(exist_ok=True)

        data_path = outputs_dir / "uploaded_jobs.csv"
        with open(data_path, "wb") as file_obj:
            file_obj.write(uploaded_file.getbuffer())

        try:
            results = analyzer.run_pipeline(
                csv_path=str(data_path),
                role_keyword=role,
                output_csv="outputs/top_skills_streamlit.csv",
                plot_path="outputs/top_skills_streamlit.png",
                wordcloud_path="outputs/top_skills_streamlit_wordcloud.png",
                top_n=top_n,
            )

            st.subheader("Top skills (keyword-based)")
            st.dataframe(results["keyword_frequency"], use_container_width=True)

            st.subheader("Top TF-IDF terms")
            st.dataframe(results["tfidf_terms"], use_container_width=True)

            st.subheader("Combined trending terms")
            st.dataframe(results["combined_trends"], use_container_width=True)

            bar_path = Path("outputs/top_skills_streamlit.png")
            if bar_path.exists():
                st.image(str(bar_path), caption=f"Top skills bar chart for {role}")

            wc_path = Path("outputs/top_skills_streamlit_wordcloud.png")
            if wc_path.exists():
                st.image(str(wc_path), caption=f"Top skills word cloud for {role}")
        except Exception as exc:
            st.exception(exc)
