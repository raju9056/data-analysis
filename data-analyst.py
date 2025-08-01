import requests
import re
import time
import os
import pandas as pd
import sqlparse
from sqlalchemy import create_engine, text, inspect
import json

# Config (set your credentials and schema info appropriately)
ILIAD_KEY = ""
ILIAD_URL = ""
DB_HOST = ""
DB_PORT = "5432"
DB_NAME = ""
DB_USER = ""
DB_PASS = ""
DB_SCHEMA = ""

SCHEMA_CACHE_FILE = "cached_schema.json"

# DB Setup
engine = create_engine(f'postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}')

def load_schema_info():
    if os.path.exists(SCHEMA_CACHE_FILE):
        with open(SCHEMA_CACHE_FILE, "r") as f:
            return json.load(f)

    inspector = inspect(engine)
    schema_info = {}
    for table in inspector.get_table_names(schema=DB_SCHEMA):
        columns = inspector.get_columns(table, schema=DB_SCHEMA)
        col_desc = [f"{col['name']} ({str(col['type'])})" for col in columns]
        schema_info[table] = col_desc

    with open(SCHEMA_CACHE_FILE, "w") as f:
        json.dump(schema_info, f, indent=2)

    return schema_info

def is_safe_sql(sql):
    try:
        parsed = sqlparse.parse(sql)[0]
        return parsed.get_type().upper() == "SELECT"
    except:
        return False

def get_sql_from_question(question, schema_info):
    schema_txt = "\n\n".join([f"Table: {tbl}\nColumns: {', '.join(cols)}" for tbl, cols in schema_info.items()])
    prompt = f"""
        You are a data analyst with access to a PostgreSQL database under schema `{DB_SCHEMA}`.

        Schema:
        {schema_txt}

        User Question: {question}

        Rules:
        - Return only a safe SELECT SQL query.
        - Pull only necessary columns and rows.
        - Only pull full table if it's absolutely required for analysis.
        - Do not include any explanation or markdown — only raw SQL.
    """

    payload = {
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0
    }

    resp = requests.post(
        url=f"{ILIAD_URL}api/v1/chat/claude-3.5-sonnet",
        json=payload,
        headers={"x-api-key": ILIAD_KEY}
    )
    resp.raise_for_status()
    return resp.json()['completion']['content'].strip()

def run_sql(sql):
    start = time.time()
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn)
    duration = round(time.time() - start, 2)
    return df, duration

def get_analysis_code(df, user_question, max_attempts=5):
    attempts = 0
    errors = []

    column_info = [f"{col} ({dtype})" for col, dtype in zip(df.columns, df.dtypes)]
    sample_data = df.head(5).to_dict(orient="records")

    messages = [{
        "role": "user",
        "content": f"""
You are a Python data analyst helping business users understand their data.

You are given a pandas DataFrame `df` with:
- Columns: {column_info}
- Sample rows: {sample_data}

User Question: "{user_question}"

Write Python code to:
- Analyze the data to answer the question
- If a chart is helpful, use matplotlib or seaborn
- Save chart as 'output-1/chart.png' and a short summary to 'output-1/summary.txt'

Only return Python code inside ```python ... ```
        """.strip()
    }]

    while attempts < max_attempts:
        attempts += 1
        try:
            resp = requests.post(
                url=f"{ILIAD_URL}api/v1/chat/claude-3.7-sonnet",
                json={"messages": messages, "temperature": 0},
                headers={"x-api-key": ILIAD_KEY}
            )
            resp.raise_for_status()
            response = resp.json()
            content = response['completion']['content'].strip()
            messages.append({"role": "assistant", "content": content})

            code_match = re.search(r"```python(.*?)```", content, re.S)
            if code_match:
                return code_match.group(1).strip()

            return None
        except Exception as e:
            error_message = f"Attempt {attempts} failed with error: {e}"
            print(error_message)
            messages.append({"role": "user", "content": f"Refine the previous code. Error: {error_message}"})
            errors.append(error_message)

    raise Exception("Max retry limit reached for generating Python code")

def run_python_code(code, df):
    globals_dict = {"pd": pd, "df": df.copy()}
    exec(code, globals_dict)
    return globals_dict.get("result", "Execution complete")

def display_outputs():
    output_path = "output-1"
    result_output = []
    if os.path.exists(output_path):
        for fname in os.listdir(output_path):
            if fname.endswith(".png") or fname.endswith(".jpg"):
                result_output.append(f"[Image] {os.path.join(output_path, fname)}")
            elif fname.endswith(".txt"):
                with open(os.path.join(output_path, fname), 'r') as f:
                    result_output.append(f"[Text File: {fname}]\n" + f.read())
    return result_output

def run_pipeline(question, input_file=None, max_attempts=5):
    if input_file:
        print(f"\nLoading data from file: {input_file}")
        if input_file.endswith(".csv"):
            df = pd.read_csv(input_file)
        elif input_file.endswith(".xlsx"):
            df = pd.read_excel(input_file)
        else:
            return {"error": "Unsupported file type. Only CSV and XLSX are supported."}
        print(f" Loaded {len(df)} rows from file.")
        sql = None
    else:
        schema_info = load_schema_info()

        for attempt in range(1, max_attempts + 1):
            print(f"\nSQL Generation Attempt {attempt}")
            sql = get_sql_from_question(question, schema_info)
            print("\nGenerated SQL:\n", sql)

            if not is_safe_sql(sql):
                return {"error": "Unsafe SQL generated.", "sql": sql}

            try:
                print("\nRunning SQL...")
                df, duration = run_sql(sql)
                print(f" Pulled {len(df)} rows in {duration} seconds.")
                break
            except Exception as e:
                print(f"SQL execution error: {e}")
                question += f"\nNOTE: The SQL failed with:\n{e}\nRegenerate corrected SQL."
                if attempt == max_attempts:
                    return {"error": "Max SQL retries reached", "sql": sql, "exception": str(e)}

    try:
        code = get_analysis_code(df, question)
        if not code:
            return {"sql": sql, "error": "No Python code generated."}

        result = run_python_code(code, df)
        files = display_outputs()
        return {
            "sql": sql,
            "generated_code": code,
            "execution_result": result,
            "files": files
        }
    except Exception as e:
        return {
            "sql": sql,
            "data_sample": df.head().to_dict(),
            "error": f"Python analysis failed: {e}"
        }

# --- Run Example ---
if __name__ == "__main__":
    q = "Which forms have the highest abandonment rates?"
    # Uncomment based on desired input:
    # res = run_pipeline(q)  # From DB
    # res = run_pipeline(q, input_file="data/forms.csv")  # From CSV
    # res = run_pipeline(q, input_file="data/forms.xlsx")  # From XLSX

    res = run_pipeline(q)

    print("\nFinal Result:")
    if 'execution_result' in res:
        print(res['execution_result'])
    if 'files' in res:
        print("\nOutput Files:")
        for f in res['files']:
            print(f)
    elif 'error' in res:
        print("\nError:", res['error'])
