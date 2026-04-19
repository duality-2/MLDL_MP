import hashlib
import os
from io import BytesIO
from typing import Iterable, Tuple

import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


def fs_to_str(itemset: Iterable[str]) -> str:
    return ", ".join(sorted(list(itemset)))


def rule_to_str(ant: Iterable[str], con: Iterable[str]) -> str:
    return f"{fs_to_str(ant)} -> {fs_to_str(con)}"


def dataframe_hash(df: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(df, index=True).values
    return hashlib.md5(hashed.tobytes()).hexdigest()


def get_file_bytes(uploaded_file=None, fallback_filename: str = "Assignment-1_Data.csv") -> bytes:
    if uploaded_file is not None:
        return uploaded_file.getvalue()

    fallback_candidates = [
        fallback_filename,
        os.path.join(os.path.dirname(__file__), fallback_filename),
        os.path.join(os.getcwd(), fallback_filename),
    ]
    for fallback in fallback_candidates:
        if os.path.exists(fallback):
            with open(fallback, "rb") as f:
                return f.read()

    raise FileNotFoundError(fallback_filename)


def preprocess_data(file_bytes: bytes, countries: Tuple[str, ...]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    log_rows = []

    def add_log(step: str, current_rows: int, previous_rows: int) -> None:
        log_rows.append(
            {
                "Step": step,
                "Rows Remaining": int(current_rows),
                "Rows Removed in Step": int(previous_rows - current_rows),
            }
        )

    df = pd.read_csv(
        BytesIO(file_bytes),
        sep=";",
        encoding="utf-8-sig",
        dtype={"BillNo": str},
    )
    prev = len(df)
    add_log("Loaded CSV", len(df), prev)

    prev = len(df)
    df["Price"] = (
        df["Price"].astype(str).str.replace(",", ".", regex=False).str.strip()
    )
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    add_log("Fixed Price decimal comma", len(df), prev)

    prev = len(df)
    df = df.dropna(subset=["Itemname"])
    add_log("Dropped null Itemname", len(df), prev)

    prev = len(df)
    df = df[df["Quantity"] > 0]
    add_log("Removed Quantity <= 0", len(df), prev)

    prev = len(df)
    df = df[df["Price"] > 0]
    add_log("Removed Price <= 0", len(df), prev)

    prev = len(df)
    df = df.drop_duplicates()
    add_log("Dropped duplicates", len(df), prev)

    prev = len(df)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["MonthName"] = df["Date"].dt.strftime("%b")
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["Hour"] = df["Date"].dt.hour
    add_log("Parsed Date + extracted calendar features", len(df), prev)

    prev = len(df)
    df["Itemname"] = df["Itemname"].astype(str).str.strip().str.upper()
    add_log("Standardized Itemname", len(df), prev)

    prev = len(df)
    df["Revenue"] = df["Quantity"] * df["Price"]
    add_log("Added Revenue", len(df), prev)

    prev = len(df)
    if countries:
        df = df[df["Country"].isin(countries)]
    add_log("Applied Country filter", len(df), prev)

    log_df = pd.DataFrame(log_rows)
    log_df["Total Rows Removed (Cumulative)"] = (
        log_df["Rows Removed in Step"].cumsum()
    )

    return df, log_df


def run_fp_growth_pipeline(
    _data_hash: str,
    df: pd.DataFrame,
    top_n: int,
    min_support: float,
    min_confidence: float,
    min_lift: float,
):
    item_freq = df["Itemname"].value_counts()
    top_items = item_freq.head(top_n).index
    basket_df = df[df["Itemname"].isin(top_items)].copy()

    transactions = (
        basket_df.groupby("BillNo")["Itemname"]
        .apply(list)
        .reset_index(name="Items")
    )

    if len(transactions) < 10:
        return {
            "error": "Filtered basket has fewer than 10 transactions."
        }

    te = TransactionEncoder()
    te_ary = te.fit(transactions["Items"]).transform(transactions["Items"])
    basket_encoded = pd.DataFrame(te_ary, columns=te.columns_)

    itemsets = fpgrowth(
        basket_encoded,
        min_support=min_support,
        use_colnames=True,
        max_len=4,
    )

    if itemsets.empty:
        rules = pd.DataFrame()
    else:
        rules = association_rules(itemsets, metric="lift", min_threshold=min_lift)
        if not rules.empty:
            rules = rules[rules["confidence"] >= min_confidence]
            rules = rules.sort_values("lift", ascending=False)

    return {
        "error": None,
        "basket_df": basket_df,
        "transactions": transactions,
        "basket_encoded": basket_encoded,
        "itemsets": itemsets,
        "rules": rules,
    }


def build_lift_matrix(top_rules: pd.DataFrame) -> pd.DataFrame:
    pairs = []
    for _, row in top_rules.iterrows():
        if len(row["antecedents"]) == 1 and len(row["consequents"]) == 1:
            a = next(iter(row["antecedents"]))
            c = next(iter(row["consequents"]))
            pairs.append((a, c, row["lift"]))

    if not pairs:
        return pd.DataFrame()

    pair_df = pd.DataFrame(pairs, columns=["Antecedent", "Consequent", "Lift"])
    matrix = pair_df.pivot_table(
        index="Antecedent", columns="Consequent", values="Lift", aggfunc="max"
    )
    return matrix
