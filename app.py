import tempfile
import csv
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.duckdb import DuckDbTools
from agno.tools.pandas import PandasTools

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataLens · AI Analyst",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Simple Header (keeping it short for clarity) ───────────────────────────────
st.title("🔭 DataLens - AI Data Analyst")

# ── File Upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])

def preprocess_and_save(file):
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.name.endswith('.xlsx'):
            df = pd.read_excel(file)
        else:
            st.error("Unsupported file format.")
            return None, None, None

        # Save temp CSV
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as temp_file:
            temp_path = temp_file.name
            df.to_csv(temp_path, index=False, quoting=csv.QUOTE_ALL)

        return temp_path, df.columns.tolist(), df
    except Exception as e:
        st.error(f"Error: {e}")
        return None, None, None


if uploaded_file:
    temp_path, columns, df = preprocess_and_save(uploaded_file)

    if df is not None:
        st.subheader("📊 Data Preview")
        st.dataframe(df.head())

        st.subheader("📈 Basic Stats")
        st.write(df.describe())

        # ── AI Section ───────────────────────────────────────────────────────
        st.subheader("🤖 AI Analysis")

        api_key = st.text_input("Enter OpenAI API Key", type="password")

        if api_key:
            user_query = st.text_area("Ask something about your data")

            if st.button("Analyse"):
                try:
                    duckdb_tools = DuckDbTools()
                    duckdb_tools.load_local_csv_to_table(
                        path=temp_path,
                        table="uploaded_data"
                    )

                    agent = Agent(
                        model=OpenAIChat(id="gpt-4o", api_key=api_key),
                        tools=[duckdb_tools, PandasTools()],
                        system_message="You are a data analyst. Use SQL on uploaded_data.",
                        markdown=True,
                    )

                    response = agent.run(user_query)

                    st.success("✅ Result")
                    st.write(response.content)

                except Exception as e:
                    st.error(f"Error: {e}")