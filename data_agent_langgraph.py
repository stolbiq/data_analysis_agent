# High-Level Flow of the LangGraph State Machine
#
#  ┌──────────┐
#  │  START   │
#  └────┬─────┘
#       │
#       ▼
# ┌─────────────┐
# │ nl_to_sql   │
# │ (Convert NL │
# │  → SQL)     │
# └────┬────────┘
#      │
#      ▼
# ┌────────────────┐
# │ execute_sql     │
# │ (Run SQL Query) │
# └────┬───────────┘
#      │
#      ▼
# ┌─────────────────────┐
# │ generate_insights    │
# │ (Interpret Results)  │
# └────┬────────────────┘
#      │
#      ▼
#  ┌────────┐
#  │  END   │
#  └────────┘


import os
import pandas as pd
import requests
from typing import TypedDict, Optional
from google.cloud import bigquery
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import time
import logging

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
BQ_PROJECT = os.getenv("BQ_PROJECT")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")
GEMINI_MAX_TOKENS = os.getenv("GEMINI_MAX_TOKENS")
MAX_GEMINI_RETRY = 100
MAX_BIGQUERY_ROWS = 100
DATASET = "bigquery-public-data.thelook_ecommerce"
SCHEMAS = {
    "orders": [
        "order_id INTEGER",
        "user_id INTEGER",
        "status STRING (allowed values: 'Complete', 'Processing', 'Shipped', 'Cancelled', 'Returned')",
        "gender STRING (allowed values: 'F','M')",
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
        "status STRING (allowed values: 'Complete', 'Processing', 'Shipped', 'Cancelled', 'Returned')",
        "created_at TIMESTAMP",
        "shipped_at TIMESTAMP",
        "delivered_at TIMESTAMP",
        "returned_at TIMESTAMP",
        "sale_price FLOAT",
    ],
    "products": [
        "id INTEGER",
        "cost FLOAT",
        "category STRING (allowed values: 'Accessories','Plus','Swim','Active','Socks & Hosiery','Socks','Dresses','Pants & Capris','Fashion Hoodies & Sweatshirts','Skirts','Blazers & Jackets','Suits','Tops & Tees','Sweaters','Shorts','Jeans','Maternity','Sleep & Lounge','Suits & Sport Coats','Pants','Intimates','Outerwear & Coats','Underwear','Leggings','Jumpsuits & Rompers','Clothing Sets')",
        "name STRING",
        "brand STRING",
        "retail_price FLOAT",
        "department STRING (allowed values: 'Women','Men')",
        "sku STRING",
        "distribution_center_id INTEGER",
    ],
    "users": [
        "id INTEGER",
        "first_name STRING",
        "last_name STRING",
        "email STRING",
        "age INTEGER",
        "gender STRING (allowed values: 'F','M')",
        "state STRING",
        "street_address STRING",
        "postal_code STRING",
        "city STRING",
        "country STRING (allowed values: 'Brasil','Japan','United States','Colombia','Spain','China','Australia','France','Germany','Belgium','South Korea','Poland','United Kingdom','Deutschland','España')",
        "latitude FLOAT",
        "longitude FLOAT",
        "traffic_source STRING",
        "created_at TIMESTAMP",
        "user_geom GEOGRAPHY",
    ],
}


def get_response_from_llm(prompt: str) -> str | None:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
        },
    }

    resp = requests.post(url, headers=headers, json=body, timeout=100)
    data = resp.json()

    attempts = 0
    while attempts < MAX_GEMINI_RETRY:
        if "error" in data:
            attempts += 1
            logging.info(f" >> Retry attempt: {attempts}")
            resp = requests.post(url, headers=headers, json=body, timeout=100)
            data = resp.json()
            time.sleep(3)
        else:
            try:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except Exception as e:
                raise RuntimeError(f"Gemini API error: {data}") from e
    return None


class BigQueryRunner:
    def __init__(self, project: Optional[str] = BQ_PROJECT):
        self.client = bigquery.Client(project=project)

    def run_sql(self, sql: str, max_rows: int = MAX_BIGQUERY_ROWS):
        job = self.client.query(sql)
        return job.result(max_results=max_rows).to_dataframe()


def generate_sql(user_request: str) -> str:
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

    data = get_response_from_llm(prompt)
    if data is None:
        raise RuntimeError("Failed to get SQL from Gemini API.")
    return data.strip("```sql").strip("```").strip("`\n ")


class State(TypedDict, total=False):
    """
    State passed between graph nodes.

    Fields
    - user_request (str): The original natural-language question from the user.
    - generated_sql (str): SQL generated by the LLM to run against BigQuery.
    - sql_results (list[dict]): Query results serialized as a list of row dictionaries
    - insights (str): Short, actionable insights generated from the query results.
    """

    user_request: str
    generated_sql: str
    sql_results: list
    insights: str


bq_runner = BigQueryRunner(project=BQ_PROJECT)


def nl_to_sql(state: State) -> dict:
    logging.info("\n > Requesting Gemini to generate SQL query...\n")
    sql = generate_sql(state["user_request"])
    logging.info(f"\n >> Generated SQL:\n{sql}\n")
    return {"generated_sql": sql}


def execute_sql(state: State) -> dict:
    logging.info("\n > Executing SQL in BigQuery...\n")
    sql = state["generated_sql"]
    try:
        df = bq_runner.run_sql(sql)
        if not df.empty:
            logging.info(
                f"\n >> Result preview:\n{df.head(10).to_markdown(index=False)}\n"
            )
        else:
            logging.info("\n >> No rows returned.")
        return {"sql_results": df.to_dict(orient="records")}
    except Exception as e:
        return {"sql_results": [{"error": str(e)}]}


def generate_insights(state: State) -> dict:
    logging.info("\n > Generating insights...\n")

    df = pd.DataFrame(state.get("sql_results", []))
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

    insights = get_response_from_llm(prompt)
    if insights is None:
        raise RuntimeError("Failed to get insights from Gemini API.")
    cleaned_insights = insights.strip()
    logging.info(f"\n >> Insights:\n{cleaned_insights}\n")
    return {"insights": cleaned_insights}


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
    logging.info(">>>>>>> E-commerce Data Agent (LangGraph + BigQuery) <<<<<<<")
    question = input("\n > Ask your question: ").strip()
    state = {"user_request": question}
    graph.invoke(state)


if __name__ == "__main__":
    run_agent()
