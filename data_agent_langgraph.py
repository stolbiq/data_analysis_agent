import os
import json
import pandas as pd
import requests
from typing import TypedDict, Optional
from google.cloud import bigquery
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
BQ_PROJECT = os.getenv("BQ_PROJECT")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")
GEMINI_MAX_TOKENS = os.getenv("GEMINI_MAX_TOKENS")
DATASET = "bigquery-public-data.thelook_ecommerce"
SCHEMAS = {
    "orders": [
        "order_id INTEGER",
        "user_id INTEGER",
        "status STRING",
        "gender STRING",
        "created_at TIMESTAMP",
        "returned_at TIMESTAMP",
        "shipped_at TIMESTAMP",
        "delivered_at TIMESTAMP",
        "num_of_item INTEGER",
    ],
    "order_items": [
        "id INTEGER",
        "order_id INTEGER",
        "user_id INTEGER",
        "product_id INTEGER",
        "inventory_item_id INTEGER",
        "status STRING",
        "created_at TIMESTAMP",
        "shipped_at TIMESTAMP",
        "delivered_at TIMESTAMP",
        "returned_at TIMESTAMP",
        "sale_price FLOAT",
    ],
    "products": [
        "id INTEGER",
        "cost FLOAT",
        "category STRING",
        "name STRING",
        "brand STRING",
        "retail_price FLOAT",
        "department STRING",
        "sku STRING",
        "distribution_center_id INTEGER",
    ],
    "users": [
        "id INTEGER",
        "first_name STRING",
        "last_name STRING",
        "email STRING",
        "age INTEGER",
        "gender STRING",
        "state STRING",
        "street_address STRING",
        "postal_code STRING",
        "city STRING",
        "country STRING",
        "latitude FLOAT",
        "longitude FLOAT",
        "traffic_source STRING",
        "created_at TIMESTAMP",
        "user_geom GEOGRAPHY",
    ],
}


class BigQueryRunner:
    def __init__(self, project: Optional[str] = None):
        self.client = bigquery.Client(project=project) if project else bigquery.Client()

    def run_sql(self, sql: str, max_rows: int = 100):
        print(f"\n Executing SQL:\n{sql}\n")
        job = self.client.query(sql)
        return job.result(max_results=max_rows).to_dataframe()


def gemini_generate_sql(user_request: str) -> str:
    if not GEMINI_API_KEY:
        raise ValueError("Please set GEMINI_API_KEY in your environment.")

    schema_text = "\n\n".join(
        [
            f"{tbl} table schema:\n" + "\n".join(["  - " + col for col in cols])
            for tbl, cols in SCHEMAS.items()
        ]
    )

    prompt = f"""
    You are a data analyst generating SQL for BigQuery.
    Use only the following tables from the dataset `{DATASET}`:
    {schema_text}

    - Only use existing columns exactly as defined above.
    - Common joins:
        * orders.order_id = order_items.order_id
        * order_items.product_id = products.id
        * orders.user_id = users.id
    - Use standard SQL syntax.
    - Do not explain; output only SQL.
    - Limit results to 50 rows unless explicitly asked for more.

    User question:
    {user_request}
    """

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            #  "maxOutputTokens": GEMINI_MAX_TOKENS
        },
    }

    resp = requests.post(url, headers=headers, json=body, timeout=100)
    data = resp.json()
    try:
        return (
            data["candidates"][0]["content"]["parts"][0]["text"]
            .strip("```sql")
            .strip("```")
            .strip("`\n ")
        )
    except Exception as e:
        raise RuntimeError(f"Gemini API error: {data}") from e


class State(TypedDict, total=False):
    user_request: str
    generated_sql: str
    df_json: list
    insights: str


bq_runner = BigQueryRunner(project=BQ_PROJECT)


def nl_to_sql(state: State) -> dict:
    sql = gemini_generate_sql(state["user_request"])
    return {"generated_sql": sql}


def execute_sql(state: State) -> dict:
    sql = state["generated_sql"]
    try:
        df = bq_runner.run_sql(sql)
        return {"df_json": df.to_dict(orient="records")}
    except Exception as e:
        return {"df_json": [{"error": str(e)}]}
    
def generate_insights(state: State) -> dict:
    if not GEMINI_API_KEY:
        raise ValueError("Please set GEMINI_API_KEY in your environment.")

    df = pd.DataFrame(state.get("df_json", []))
    if df.empty or "error" in df.columns:
        return {"insights": "No insights due to empty result or SQL error."}

    limited_data = df.head(50).to_json(orient="records")

    prompt = f"""
    You are a senior business data analyst.
    The following data is query output from a retail e-commerce dataset.

    Return 3-5 short, actionable insights.
    Focus on customer behavior, product trends, or revenue drivers.
    Keep it sharp. No fluff. No repeating the data. Avoid SQL talk.

    Data Preview (JSON):
    {limited_data}
    """

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }

    resp = requests.post(url, headers=headers, json=body, timeout=100)
    data = resp.json()

    try:
        insights = data["candidates"][0]["content"]["parts"][0]["text"]
        return {"insights": insights.strip()}
    except Exception as e:
        return {"insights": f"LLM insight error: {data}"}


builder = StateGraph(State, input_schema=State, output_schema=State)
builder.add_node("nl_to_sql", nl_to_sql)
builder.add_node("execute_sql", execute_sql)
builder.add_node("generate_insights", generate_insights)
builder.add_edge(START, "nl_to_sql")
builder.add_edge("nl_to_sql", "execute_sql")
builder.add_edge("execute_sql", "generate_insights")
builder.add_edge("generate_insights", END)
graph = builder.compile()


def run_agent():
    print(">>>>>>> E-commerce Data Agent (LangGraph + BigQuery)")
    question = input("\nAsk your question: ").strip()
    state = {"user_request": question}
    result = graph.invoke(state)

    print("\n SQL Generated:\n", result["generated_sql"])
    df = pd.DataFrame(result["df_json"])
    if "error" in df.columns:
        print("\n Error:", df["error"].iloc[0])
    elif not df.empty:
        print("\n Result preview:")
        print(df.head(10).to_markdown(index=False))
    else:
        print("No rows returned.")

    if "insights" in result:
        print("\n💡 Insights:")
        print(result["insights"])


if __name__ == "__main__":
    run_agent()
