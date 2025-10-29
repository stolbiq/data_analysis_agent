# E-commerce Data Analysis Agent

A lightweight data analysis agent that converts natural language into SQL (via Gemini), executes queries against **BigQuery**, and returns results along with concise insights.

---

## Project Installation

### Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate
```

### Install dependencies
```bash
pip install -r requirements.txt
```

### Configure environment variables
Create a `.env` file in the project root:
```bash
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
BQ_PROJECT=YOUR_BQ_PROJECT
GEMINI_MODEL=gemini-2.5-pro
GEMINI_MAX_TOKENS=1024
```

---

## Run the Project
```bash
source .venv/bin/activate
python data_agent_langgraph.py
```

---

## Brief Technical Explanation
### Reasoning 
- BigQuery is used for scalable, serverless analytics on the public dataset. 
- Gemini (Generative Language API) is used for controlled NL -> SQL and insight summarization (low temperature, prompt constraints to reduce hallucination).
### Data flow with LangGraph
- User -> nl_to_sql (Gemini) -> execute_sql (BigQueryRunner -> pandas) -> generate_insights (Gemini) -> results. 
- State (user_request, generated_sql, sql_results, insights) passes between nodes.
### Error handling & fallbacks 
- LLM calls use retries and strict, schema‑aware prompts; table schemas are embedded in the prompt to prevent references to non‑existent columns and values.  
- BigQuery execution wrapped in try/except and returns error info in sql_results; insight step returns a short message when results are empty or errored.

---

## Agent in Action

```
>>>>>>> E-commerce Data Agent (LangGraph + BigQuery) <<<<<<<

 > Ask your question: Which brands should we push for Christmas?

 > Requesting Gemini to generate SQL query...


 >> Generated SQL:
SELECT
    p.brand,
    SUM(oi.sale_price) AS total_revenue,
    SUM(oi.sale_price - p.cost) AS total_profit,
    COUNT(DISTINCT o.order_id) AS number_of_orders
  FROM
    `bigquery-public-data.thelook_ecommerce.orders` AS o
    JOIN `bigquery-public-data.thelook_ecommerce.order_items` AS oi ON o.order_id = oi.order_id
    JOIN `bigquery-public-data.thelook_ecommerce.products` AS p ON oi.product_id = p.id
  WHERE
    EXTRACT(MONTH FROM o.created_at) IN (11, 12)
    AND o.status NOT IN ('Cancelled', 'Returned')
    AND p.brand IS NOT NULL
    AND p.brand != ''
  GROUP BY
    1
  ORDER BY
    total_profit DESC
  LIMIT 50


 > Executing SQL in BigQuery...


 >> Result preview:
| brand             |   total_revenue |   total_profit |   number_of_orders |
|:------------------|----------------:|---------------:|-------------------:|
| Calvin Klein      |        17738.2  |        9301.57 |                291 |
| Carhartt          |        17184.8  |        9168.05 |                280 |
| Diesel            |        17902    |        8894.07 |                133 |
| True Religion     |        17086.8  |        8089.8  |                 80 |
| Tommy Hilfiger    |        14067.5  |        7934.14 |                154 |
| The North Face    |        12652.3  |        7020.29 |                 27 |
| 7 For All Mankind |        14008.3  |        6709.79 |                 86 |
| Volcom            |        10861.1  |        5331.58 |                186 |
| Orvis             |        10049    |        5330.46 |                 70 |
| Columbia          |         9694.32 |        5280.46 |                149 |


 > Generating insights...


 >> Insights:
Here are 4 actionable insights based on the data:

1.  **High-ticket brands drive revenue with few orders.** Diesel and True Religion are top revenue generators but from a small customer base (133 and 80 orders, respectively). Focus retention and loyalty marketing on these high-spending customers.

2.  **Allegra K is a volume play with low value per order.** With 539 orders, it has the broadest customer reach but low revenue. Implement strategies to increase its average order value, such as product bundling or a "spend more, save more" promotion.

3.  **Niche outdoor brands are highly profitable.** The North Face and Arc'teryx have extremely high revenue per order despite low volume. Ensure these premium products are in stock and visible, as each sale significantly impacts the bottom line.

4.  **Some popular brands are underperforming on profit.** Levi's, Nautica, and Hurley generate a high number of orders but have lower profit margins. Review their discount strategies to improve profitability without sacrificing their popularity.
```