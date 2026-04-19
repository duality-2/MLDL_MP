from io import BytesIO
from typing import Iterable, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from mba_core import (
    build_lift_matrix,
    dataframe_hash,
    fs_to_str,
    get_file_bytes,
    preprocess_data as core_preprocess_data,
    run_fp_growth_pipeline as core_run_fp_growth_pipeline,
)


st.set_page_config(page_title="Market Basket Analysis — FP-Growth", layout="wide")
st.title("Market Basket Analysis — FP-Growth")


@st.cache_data(show_spinner=False)
def preprocess_data(file_bytes: bytes, countries: Tuple[str, ...]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return core_preprocess_data(file_bytes=file_bytes, countries=countries)


@st.cache_data(show_spinner=False)
def run_fp_growth_pipeline(
    _data_hash: str,
    df: pd.DataFrame,
    top_n: int,
    min_support: float,
    min_confidence: float,
    min_lift: float,
):
    return core_run_fp_growth_pipeline(
        _data_hash=_data_hash,
        df=df,
        top_n=top_n,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
    )


# Sidebar controls
st.sidebar.header("Controls")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

# Determine available countries from current source so multiselect is dynamic
available_countries = []
source_bytes_for_country = None
try:
    source_bytes_for_country = get_file_bytes(uploaded_file)
    country_probe = pd.read_csv(
        BytesIO(source_bytes_for_country),
        sep=";",
        encoding="utf-8-sig",
    )
    if "Country" in country_probe.columns:
        available_countries = (
            country_probe["Country"].dropna().astype(str).sort_values().unique().tolist()
        )
except Exception:
    available_countries = ["United Kingdom"]

if "United Kingdom" in available_countries:
    default_country = ["United Kingdom"]
elif available_countries:
    default_country = [available_countries[0]]
else:
    default_country = ["United Kingdom"]

selected_countries = st.sidebar.multiselect(
    "Country filter",
    options=available_countries if available_countries else ["United Kingdom"],
    default=default_country,
)

top_n_items = st.sidebar.slider("TOP_N_ITEMS", min_value=50, max_value=300, value=150)
min_support = st.sidebar.slider(
    "min_support", min_value=0.01, max_value=0.2, step=0.005, value=0.03
)
min_confidence = st.sidebar.slider(
    "min_confidence", min_value=0.1, max_value=0.9, step=0.05, value=0.30
)
min_lift = st.sidebar.slider(
    "min_lift", min_value=1.0, max_value=10.0, step=0.1, value=1.2
)
top_n_rules = st.sidebar.slider(
    "Top N rules to display", min_value=10, max_value=100, value=20
)
run_analysis = st.sidebar.button("Run Analysis", type="primary")

param_summary = (
    f"Countries={selected_countries} | TOP_N_ITEMS={top_n_items} | "
    f"min_support={min_support:.3f} | min_confidence={min_confidence:.2f} | "
    f"min_lift={min_lift:.2f} | top_n_rules={top_n_rules}"
)

if "analysis_signature" not in st.session_state:
    st.session_state.analysis_signature = None
if "analysis_bundle" not in st.session_state:
    st.session_state.analysis_bundle = None

current_signature = (
    tuple(selected_countries),
    top_n_items,
    min_support,
    min_confidence,
    min_lift,
    top_n_rules,
    uploaded_file.name if uploaded_file is not None else "fallback",
)

if run_analysis:
    try:
        file_bytes = get_file_bytes(uploaded_file)
        processed_df, preprocess_log = preprocess_data(
            file_bytes=file_bytes,
            countries=tuple(selected_countries),
        )

        data_hash = dataframe_hash(processed_df)

        with st.spinner("Running FP-Growth..."):
            fp_bundle = run_fp_growth_pipeline(
                _data_hash=data_hash,
                df=processed_df,
                top_n=top_n_items,
                min_support=min_support,
                min_confidence=min_confidence,
                min_lift=min_lift,
            )

        if fp_bundle.get("error"):
            st.error(fp_bundle["error"] + " Please broaden filters or lower thresholds.")
            st.stop()

        st.session_state.analysis_bundle = {
            "processed_df": processed_df,
            "preprocess_log": preprocess_log,
            "fp_bundle": fp_bundle,
            "data_hash": data_hash,
            "params": {
                "top_n_items": top_n_items,
                "min_support": min_support,
                "min_confidence": min_confidence,
                "min_lift": min_lift,
                "top_n_rules": top_n_rules,
                "countries": selected_countries,
            },
        }
        st.session_state.analysis_signature = current_signature
        st.success("Analysis completed successfully.")
    except FileNotFoundError:
        st.error(
            "No uploaded file found and fallback file 'Assignment-1_Data.csv' is missing."
        )
        st.stop()
    except Exception as exc:
        st.error(f"Failed to run analysis: {exc}")
        st.stop()

if st.session_state.analysis_bundle is None:
    st.info("Configure parameters in the sidebar and click 'Run Analysis' to start.")
    st.stop()

if st.session_state.analysis_signature != current_signature:
    st.warning("Parameters changed. Click 'Run Analysis' to recompute with new settings.")

analysis = st.session_state.analysis_bundle
df = analysis["processed_df"]
preprocess_log = analysis["preprocess_log"]
fp_bundle = analysis["fp_bundle"]
itemsets = fp_bundle["itemsets"].copy()
rules = fp_bundle["rules"].copy()

with st.expander("Preprocessing Log", expanded=False):
    st.dataframe(preprocess_log, use_container_width=True)

# Prepare shared data
order_values = df.groupby("BillNo", as_index=False)["Revenue"].sum()
monthly_rev = (
    df.groupby(["Year", "Month", "MonthName"], as_index=False)["Revenue"]
    .sum()
    .sort_values(["Year", "Month"])
)
monthly_rev["YearMonth"] = (
    monthly_rev["Year"].astype(str) + "-" + monthly_rev["Month"].astype(str).str.zfill(2)
)

weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
weekday_rev = df.groupby("DayOfWeek", as_index=False)["Revenue"].sum()
weekday_rev["DayOfWeek"] = pd.Categorical(
    weekday_rev["DayOfWeek"], categories=weekday_order, ordered=True
)
weekday_rev = weekday_rev.sort_values("DayOfWeek")

# Rules display prep
if not itemsets.empty:
    itemsets["itemsets_str"] = itemsets["itemsets"].apply(fs_to_str)
    itemsets["length"] = itemsets["itemsets"].apply(len)

if not rules.empty:
    rules["antecedents_str"] = rules["antecedents"].apply(fs_to_str)
    rules["consequents_str"] = rules["consequents"].apply(fs_to_str)
    rules["rule"] = rules.apply(
        lambda r: f"{r['antecedents_str']} -> {r['consequents_str']}", axis=1
    )


def recommend_algorithm(
    n_transactions: int,
    n_items: int,
    density: float,
) -> tuple[str, list[str], list[str]]:
    reasons = []
    alternatives = []

    if n_transactions >= 1000:
        reasons.append(
            f"Dataset has many transactions ({n_transactions:,}), so candidate generation becomes expensive for Apriori."
        )
    else:
        reasons.append(
            f"Transaction count is moderate ({n_transactions:,}), so all methods are feasible."
        )

    if n_items >= 50:
        reasons.append(
            f"Item space is relatively large ({n_items:,} unique items), favoring compact-tree mining."
        )
    else:
        reasons.append(
            f"Item space is manageable ({n_items:,} unique items)."
        )

    reasons.append(
        f"Basket sparsity is high (density={density:.4f}); FP-Growth handles sparse transactional data efficiently."
        if density <= 0.12
        else f"Basket density is moderate (density={density:.4f})."
    )

    recommended = "FP-Growth"
    if n_transactions < 400 and n_items < 20 and density > 0.20:
        recommended = "Apriori"
        reasons.append(
            "For small and denser data, Apriori can be sufficiently fast and easier to explain step-by-step."
        )
    else:
        reasons.append(
            "FP-Growth avoids expensive candidate generation and is usually faster for retail basket data."
        )

    alternatives.append("Apriori: simpler baseline but slower on larger/sparser baskets.")
    alternatives.append("Eclat: can be competitive, but often needs additional optimization in Python workflows.")

    return recommended, reasons, alternatives

# Tabs
tab_eda, tab_fp, tab_rules, tab_algo = st.tabs(
    ["EDA", "FP-Growth Results", "Association Rules", "Algorithm Choice"]
)

with tab_eda:
    st.info(f"Current parameters: {param_summary}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders", int(df["BillNo"].nunique()))
    c2.metric("Unique Items", int(df["Itemname"].nunique()))
    c3.metric("Unique Customers", int(df["CustomerID"].nunique()))
    c4.metric("Total Revenue", f"{df['Revenue'].sum():,.2f}")

    col_l, col_r = st.columns(2)
    with col_l:
        top_qty = (
            df.groupby("Itemname", as_index=False)["Quantity"]
            .sum()
            .sort_values("Quantity", ascending=False)
            .head(15)
        )
        fig_top_qty = px.bar(
            top_qty,
            x="Quantity",
            y="Itemname",
            orientation="h",
            title="Top 15 Items by Quantity",
            color="Quantity",
            color_continuous_scale="Blues",
        )
        fig_top_qty.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_top_qty, use_container_width=True)

    with col_r:
        top_rev = (
            df.groupby("Itemname", as_index=False)["Revenue"]
            .sum()
            .sort_values("Revenue", ascending=False)
            .head(15)
        )
        fig_top_rev = px.bar(
            top_rev,
            x="Revenue",
            y="Itemname",
            orientation="h",
            title="Top 15 Items by Revenue",
            color="Revenue",
            color_continuous_scale="Blues",
        )
        fig_top_rev.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_top_rev, use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        fig_monthly = px.line(
            monthly_rev,
            x="YearMonth",
            y="Revenue",
            markers=True,
            title="Monthly Revenue Trend",
        )
        fig_monthly.update_traces(line={"color": "#1f77b4"})
        st.plotly_chart(fig_monthly, use_container_width=True)

    with col_r:
        fig_weekday = px.bar(
            weekday_rev,
            x="DayOfWeek",
            y="Revenue",
            title="Revenue by Day of Week",
            color="Revenue",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig_weekday, use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        hour_rev = df.groupby("Hour", as_index=False)["Revenue"].sum().sort_values("Hour")
        fig_hour = px.bar(
            hour_rev,
            x="Hour",
            y="Revenue",
            title="Revenue by Hour of Day",
            color="Revenue",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    with col_r:
        fig_order_hist = px.histogram(
            order_values,
            x="Revenue",
            nbins=40,
            title="Order Value Distribution",
            color_discrete_sequence=["#1f77b4"],
        )
        st.plotly_chart(fig_order_hist, use_container_width=True)

with tab_fp:
    st.info(f"Current parameters: {param_summary}")

    freq_count = int(len(itemsets)) if not itemsets.empty else 0
    rule_count = int(len(rules)) if not rules.empty else 0
    avg_lift = float(rules.head(top_n_rules)["lift"].mean()) if rule_count > 0 else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Frequent Itemsets found", freq_count)
    m2.metric("Association Rules generated", rule_count)
    m3.metric("Avg Lift of top rules", f"{avg_lift:.3f}")

    if itemsets.empty:
        st.warning("No frequent itemsets found. Try lowering min_support.")
    else:
        col_l, col_r = st.columns(2)
        with col_l:
            fig_support_dist = px.histogram(
                itemsets,
                x="support",
                nbins=30,
                title="Support Distribution of Frequent Itemsets",
                color_discrete_sequence=["#2e7d32"],
            )
            st.plotly_chart(fig_support_dist, use_container_width=True)

        with col_r:
            size_counts = (
                itemsets.assign(length=itemsets["itemsets"].apply(len))
                .groupby("length", as_index=False)
                .size()
                .rename(columns={"size": "count"})
            )
            fig_size_counts = px.bar(
                size_counts,
                x="length",
                y="count",
                title="Count of Itemsets by Size",
                color="count",
                color_continuous_scale="Greens",
            )
            st.plotly_chart(fig_size_counts, use_container_width=True)

        itemsets_display = itemsets.copy()
        itemsets_display["itemsets"] = itemsets_display["itemsets"].apply(fs_to_str)
        itemsets_display["length"] = itemsets_display["length"]
        itemsets_display = itemsets_display[["itemsets", "support", "length"]]

        st.dataframe(itemsets_display, use_container_width=True)
        st.download_button(
            "Download frequent itemsets CSV",
            data=itemsets_display.to_csv(index=False).encode("utf-8"),
            file_name="frequent_itemsets.csv",
            mime="text/csv",
        )

with tab_rules:
    st.info(f"Current parameters: {param_summary}")

    if rules.empty:
        st.warning(
            "No rules found with current parameters. Try lowering min_support or min_lift."
        )
    else:
        rules_filtered = rules.copy()
        if rules_filtered.empty:
            st.warning("No rules match the search text.")
        else:
            # Insights focused on rule quality and recommendation behavior (not itemset counts)
            strong_rules = rules_filtered[
                (rules_filtered["lift"] >= 2.0) & (rules_filtered["confidence"] >= 0.50)
            ]
            avg_conf = float(rules_filtered["confidence"].mean())
            avg_conv = float(rules_filtered["conviction"].replace(float("inf"), pd.NA).dropna().mean())

            consequent_counts = (
                rules_filtered["consequents_str"].value_counts() if "consequents_str" in rules_filtered.columns else pd.Series(dtype=int)
            )
            top_recommended_item = consequent_counts.index[0] if not consequent_counts.empty else "N/A"

            strongest_rule_row = rules_filtered.sort_values(
                ["lift", "confidence"], ascending=[False, False]
            ).iloc[0]

            s1, s2, s3 = st.columns(3)
            s1.metric("Strong Rules (lift>=2 & conf>=0.5)", int(len(strong_rules)))
            s2.metric("Average Confidence", f"{avg_conf:.3f}")
            s3.metric("Average Conviction", f"{avg_conv:.3f}" if pd.notna(avg_conv) else "N/A")
            st.metric("Most Frequent Consequent", top_recommended_item)

            st.caption(
                "Top rule by lift/confidence: "
                f"{strongest_rule_row['rule']} | "
                f"lift={strongest_rule_row['lift']:.3f}, "
                f"confidence={strongest_rule_row['confidence']:.3f}, "
                f"support={strongest_rule_row['support']:.3f}"
            )

            fig_scatter = px.scatter(
                rules_filtered,
                x="support",
                y="confidence",
                color="lift",
                size=rules_filtered["lift"] * 10,
                hover_name="rule",
                title="Support vs Confidence (colored by Lift)",
                color_continuous_scale="RdYlGn",
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

            col_l, col_r = st.columns(2)
            with col_l:
                top_rules_df = rules_filtered.head(top_n_rules).copy()
                fig_top_rules = px.bar(
                    top_rules_df,
                    y="rule",
                    x="lift",
                    color="confidence",
                    orientation="h",
                    title=f"Top {top_n_rules} Rules by Lift",
                    color_continuous_scale="RdYlGn",
                )
                fig_top_rules.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_top_rules, use_container_width=True)

            with col_r:
                lift_matrix = build_lift_matrix(rules_filtered.head(top_n_rules))
                if lift_matrix.empty:
                    st.warning("Not enough 1-to-1 rules for a lift matrix heatmap.")
                else:
                    fig_heatmap = px.imshow(
                        lift_matrix,
                        labels={"x": "Consequent", "y": "Antecedent", "color": "Lift"},
                        color_continuous_scale="RdYlGn",
                        title="Lift Matrix (Top 1-to-1 Rules)",
                    )
                    st.plotly_chart(fig_heatmap, use_container_width=True)

            rules_table = rules_filtered[
                [
                    "antecedents_str",
                    "consequents_str",
                    "support",
                    "confidence",
                    "lift",
                    "leverage",
                    "conviction",
                ]
            ].rename(
                columns={
                    "antecedents_str": "antecedents",
                    "consequents_str": "consequents",
                }
            )
            st.dataframe(rules_table, use_container_width=True)
            st.download_button(
                "Download rules CSV",
                data=rules_table.to_csv(index=False).encode("utf-8"),
                file_name="association_rules.csv",
                mime="text/csv",
            )

with tab_algo:
    st.info(f"Current parameters: {param_summary}")

    basket_encoded = fp_bundle.get("basket_encoded", pd.DataFrame())
    transactions_df = fp_bundle.get("transactions", pd.DataFrame())

    n_transactions = int(len(transactions_df))
    n_items = int(basket_encoded.shape[1]) if not basket_encoded.empty else int(df["Itemname"].nunique())
    density = (
        float(basket_encoded.mean().mean())
        if not basket_encoded.empty
        else 0.0
    )

    recommended, reasons, alternatives = recommend_algorithm(
        n_transactions=n_transactions,
        n_items=n_items,
        density=density,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", n_transactions)
    c2.metric("Unique Basket Items", n_items)
    c3.metric("Basket Density", f"{density:.4f}")

    st.subheader("Recommended Algorithm")
    st.success(f"Best fit for current dataset: {recommended}")

    st.subheader("Why This Is Recommended")
    for reason in reasons:
        st.write(f"- {reason}")

    st.subheader("Other Options")
    for alt in alternatives:
        st.write(f"- {alt}")

