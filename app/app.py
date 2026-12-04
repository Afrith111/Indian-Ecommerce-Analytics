
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
import joblib

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Indian E-Commerce Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# THEME
# ============================================================

BG = "#0B0D0F"
CARD = "#171B1F"
LIME = "#C8F169"
MINT = "#76E0B0"
TEAL = "#42B7A5"
WHITE = "#F1F3F0"
MUTED = "#92999B"
BORDER = "#272D30"

# ============================================================
# LOAD CSS
# ============================================================

css_path = os.path.join(os.path.dirname(__file__), "style.css")

if os.path.exists(css_path):
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "cleaned_ecommerce_data.csv"
)

MODEL_PATH = os.path.join(BASE_DIR, "models")

# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data(path):
    data = pd.read_csv(path)

    for col in ["order_date", "shipping_date", "delivered_date"]:
        if col in data.columns:
            data[col] = pd.to_datetime(data[col], errors="coerce")

    return data

df = load_data(DATA_PATH)

# ============================================================
# LOAD SAVED MODELS
# ============================================================

@st.cache_resource
def load_model(filename):
    path = os.path.join(MODEL_PATH, filename)

    if not os.path.exists(path):
        return None

    return joblib.load(path)

# ============================================================
# HELPERS
# ============================================================

def money(value):
    if pd.isna(value):
        return "₹0"
    return f"₹{value:,.0f}"

def number(value):
    if pd.isna(value):
        return "0"
    return f"{value:,.0f}"

def safe_sum(data, col):
    if col in data.columns:
        return data[col].sum()
    return 0

def safe_mean(data, col):
    if col in data.columns:
        return data[col].mean()
    return 0

def chart_theme(fig, height=350):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=MUTED, family="Inter"),
        margin=dict(l=20, r=20, t=40, b=25),
        hoverlabel=dict(
            bgcolor="#101316",
            bordercolor=LIME,
            font_color=WHITE
        )
    )
    return fig

def chart_title(title, subtitle=""):
    st.markdown(f"""
    <div class="chart-title">
        <h3>{title}</h3>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def section_title(title):
    st.markdown(f"""
    <div class="section-label">{title.upper()}</div>
    """, unsafe_allow_html=True)

def show_metric(label, value, help_text=None):
    st.metric(label, value, help=help_text)

def create_bar(data, x, y, title, color=LIME, horizontal=False):
    if horizontal:
        fig = px.bar(data, x=x, y=y, orientation="h")
    else:
        fig = px.bar(data, x=x, y=y)

    fig.update_traces(marker_color=color)
    fig.update_layout(title=title)

    return chart_theme(fig)

# ============================================================
# SIDEBAR
# ============================================================

pages = [
    "Overview",
    "Sales Analytics",
    "Product Analytics",
    "Customer Insights",
    "Order Behavior",
    "Delivery Analytics",
    "Payment Analytics",
    "Customer Feedback",
    "Data Explorer",
    "Predictive Analytics"
]

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">✦</div>
        <div>
            <h2>INDIAN E-COMMERCE</h2>
            <p>ANALYTICS PLATFORM</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sidebar-label'>WORKSPACE</div>",
                unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("<div class='sidebar-label'>GLOBAL FILTERS</div>",
                unsafe_allow_html=True)

    filtered = df.copy()

    # Date filter
    if "order_date" in df.columns and df["order_date"].notna().any():

        min_date = df["order_date"].min().date()
        max_date = df["order_date"].max().date()

        date_range = st.date_input(
            "Order Date",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )

        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range

            filtered = filtered[
                filtered["order_date"].between(
                    pd.Timestamp(start_date),
                    pd.Timestamp(end_date) + pd.Timedelta(days=1)
                )
            ]

    # Gender
    if "gender" in df.columns:
        genders = sorted(df["gender"].dropna().unique().tolist())

        selected_gender = st.multiselect(
            "Gender",
            genders,
            default=genders
        )

        if selected_gender:
            filtered = filtered[filtered["gender"].isin(selected_gender)]

    # Region
    if "delivery_region" in df.columns:
        regions = sorted(df["delivery_region"].dropna().unique().tolist())

        selected_regions = st.multiselect(
            "Region",
            regions,
            default=regions
        )

        if selected_regions:
            filtered = filtered[
                filtered["delivery_region"].isin(selected_regions)
            ]

    # Payment
    if "payment_mode" in df.columns:
        payments = sorted(df["payment_mode"].dropna().unique().tolist())

        selected_payments = st.multiselect(
            "Payment Mode",
            payments,
            default=payments
        )

        if selected_payments:
            filtered = filtered[
                filtered["payment_mode"].isin(selected_payments)
            ]

    # Delivery status
    if "delivery_status" in df.columns:
        statuses = sorted(df["delivery_status"].dropna().unique().tolist())

        selected_statuses = st.multiselect(
            "Delivery Status",
            statuses,
            default=statuses
        )

        if selected_statuses:
            filtered = filtered[
                filtered["delivery_status"].isin(selected_statuses)
            ]

    st.markdown("---")

    st.markdown("<div class='sidebar-label'>DATASET STATUS</div>",
                unsafe_allow_html=True)

    st.markdown("""
    <div class="dataset-status">
        <div class="status-indicator"></div>
        Dataset Connected
    </div>
    """, unsafe_allow_html=True)

    st.caption(f"{len(filtered):,} filtered records / {len(df):,} total")

# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="dashboard-header">
    <div class="eyebrow">BUSINESS INTELLIGENCE / INDIA</div>
    <h1>Indian E-Commerce Analytics</h1>
    <p class="subtitle">
        Sales, customer behavior, product & business performance analytics
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="page-heading">
    <h2>{page}</h2>
    <p>Explore and monitor business performance</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# GLOBAL KPI CALCULATIONS
# ============================================================

total_sales = safe_sum(filtered, "sales")
total_revenue = safe_sum(filtered, "revenue")
total_profit = safe_sum(filtered, "profit")
total_orders = len(filtered)

aov = total_revenue / total_orders if total_orders else 0
profit_margin = (total_profit / total_revenue * 100) if total_revenue else 0
avg_discount = safe_mean(filtered, "discount")
customers = filtered["customer_id"].nunique() if "customer_id" in filtered.columns else 0

# ============================================================
# KPI CARDS
# ============================================================

section_title("Business Overview")

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">TOTAL SALES</div>
        <div class="kpi-value">{total_sales:,.0f}</div>
        <div class="kpi-footer">Sales volume</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">TOTAL REVENUE</div>
        <div class="kpi-value">{money(total_revenue)}</div>
        <div class="kpi-footer">Revenue generated</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">TOTAL PROFIT</div>
        <div class="kpi-value">{money(total_profit)}</div>
        <div class="kpi-footer">Profit recorded</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">PROFIT MARGIN</div>
        <div class="kpi-value">{profit_margin:.2f}%</div>
        <div class="kpi-footer">Profit / revenue</div>
    </div>
    """, unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)

with k1:
    show_metric("Total Orders", number(total_orders))

with k2:
    show_metric("Average Order Value", money(aov))

with k3:
    show_metric("Average Discount", f"{avg_discount:.2f}%")

with k4:
    show_metric("Unique Customers", number(customers))

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    if "order_date" in filtered.columns:

        temp = filtered.dropna(subset=["order_date", "revenue"]).copy()
        temp["month"] = temp["order_date"].dt.to_period("M").astype(str)

        monthly = temp.groupby("month")["revenue"].sum().reset_index()

        c1, c2 = st.columns([1.6, 1])

        with c1:
            chart_title("Revenue Trend", "Monthly revenue performance")

            fig = px.area(
                monthly,
                x="month",
                y="revenue",
                markers=True
            )

            fig.update_traces(
                line_color=LIME,
                fillcolor="rgba(200,241,105,0.15)"
            )

            fig = chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            chart_title("Sales by Region", "Regional sales distribution")

            region_data = (
                filtered.groupby("delivery_region", dropna=False)["sales"]
                .sum()
                .reset_index()
                .sort_values("sales")
            )

            fig = px.bar(
                region_data,
                x="sales",
                y="delivery_region",
                orientation="h"
            )

            fig.update_traces(marker_color=MINT)
            fig = chart_theme(fig)

            st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Top Product Categories", "Sales by subcategory")

        category_data = (
            filtered.groupby("product_subcategory")["sales"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            category_data,
            x="sales",
            y="product_subcategory",
            orientation="h"
        )

        fig.update_traces(marker_color=LIME)
        fig.update_layout(yaxis={"categoryorder": "total ascending"})

        fig = chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Delivery Status", "Order status distribution")

        status_data = filtered["delivery_status"].fillna("Unknown").value_counts().reset_index()
        status_data.columns = ["status", "count"]

        fig = px.pie(
            status_data,
            names="status",
            values="count",
            hole=0.65
        )

        fig = chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Sales vs Profit", "Financial comparison")

        fig = px.scatter(
            filtered,
            x="sales",
            y="profit",
            color="delivery_region",
            opacity=0.6
        )

        fig = chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Payment Mode Distribution", "Orders by payment method")

        payment_data = filtered["payment_mode"].fillna("Unknown").value_counts().reset_index()
        payment_data.columns = ["payment", "count"]

        fig = px.bar(
            payment_data,
            x="payment",
            y="count"
        )

        fig.update_traces(marker_color=TEAL)
        fig = chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# SALES ANALYTICS
# ============================================================

elif page == "Sales Analytics":

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Sales Distribution", "Distribution of sales")

        fig = px.histogram(filtered, x="sales", nbins=40)
        fig.update_traces(marker_color=LIME)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Revenue vs Profit", "Financial relationship")

        fig = px.scatter(
            filtered,
            x="revenue",
            y="profit",
            color="delivery_region",
            opacity=0.6
        )

        fig = chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    if "order_date" in filtered.columns:

        monthly = filtered.dropna(subset=["order_date"]).copy()
        monthly["month"] = monthly["order_date"].dt.to_period("M").astype(str)

        monthly_data = monthly.groupby("month")[["sales", "revenue", "profit"]].sum().reset_index()

        chart_title("Monthly Sales, Revenue & Profit", "Financial trend")

        fig = px.line(
            monthly_data,
            x="month",
            y=["sales", "revenue", "profit"],
            markers=True
        )

        fig = chart_theme(fig, 450)
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Profit by Region", "Regional profitability")

        data = filtered.groupby("delivery_region")["profit"].sum().reset_index()

        fig = px.bar(data, x="delivery_region", y="profit")
        fig.update_traces(marker_color=MINT)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Discount vs Sales", "Discount impact")

        fig = px.scatter(
            filtered,
            x="discount",
            y="sales",
            opacity=0.5
        )

        fig = chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PRODUCT ANALYTICS
# ============================================================

elif page == "Product Analytics":

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Top 10 Subcategories", "Ranked by sales")

        data = filtered.groupby("product_subcategory")["sales"].sum().nlargest(10).reset_index()

        fig = px.bar(
            data,
            x="sales",
            y="product_subcategory",
            orientation="h"
        )

        fig.update_traces(marker_color=LIME)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Profit by Subcategory", "Product profitability")

        data = filtered.groupby("product_subcategory")["profit"].sum().nlargest(10).reset_index()

        fig = px.bar(
            data,
            x="profit",
            y="product_subcategory",
            orientation="h"
        )

        fig.update_traces(marker_color=MINT)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    chart_title("Product Price Comparison", "Real price vs marketing price")

    price_data = filtered[[
        "product_real_price",
        "product_marketing_price"
    ]].dropna()

    fig = px.scatter(
        price_data,
        x="product_real_price",
        y="product_marketing_price",
        opacity=0.5
    )

    fig = chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    chart_title("Discount Distribution", "Discount values")

    fig = px.histogram(filtered, x="discount", nbins=30)
    fig.update_traces(marker_color=TEAL)
    fig = chart_theme(fig)

    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# CUSTOMER INSIGHTS
# ============================================================

elif page == "Customer Insights":

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Age Distribution", "Customer age")

        fig = px.histogram(filtered, x="age", nbins=25)
        fig.update_traces(marker_color=LIME)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Customer Gender", "Gender distribution")

        data = filtered["gender"].fillna("Unknown").value_counts().reset_index()
        data.columns = ["gender", "count"]

        fig = px.pie(data, names="gender", values="count", hole=0.6)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    chart_title("Age vs Revenue", "Customer age and spending")

    fig = px.scatter(
        filtered,
        x="age",
        y="revenue",
        color="gender",
        opacity=0.5
    )

    fig = chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        chart_title("App Usage", "Hours spent using the app")

        fig = px.histogram(
            filtered,
            x="total_hours_spent_on_app",
            nbins=30
        )

        fig.update_traces(marker_color=MINT)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Customer Order Frequency", "Orders placed by customers")

        fig = px.histogram(
            filtered,
            x="number_of_times_ordered",
            nbins=30
        )

        fig.update_traces(marker_color=TEAL)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# ORDER BEHAVIOR
# ============================================================

elif page == "Order Behavior":

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Orders Distribution", "Number of orders")

        fig = px.histogram(filtered, x="number_of_times_ordered", nbins=30)
        fig.update_traces(marker_color=LIME)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Orders Accepted", "Accepted orders distribution")

        fig = px.histogram(filtered, x="number_of_times_orders_accepted", nbins=30)
        fig.update_traces(marker_color=MINT)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Orders Declined", "Declined orders distribution")

        fig = px.histogram(filtered, x="number_of_times_orders_declined", nbins=30)
        fig.update_traces(marker_color="#FF7979")
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Accepted vs Declined", "Order behavior")

        data = pd.DataFrame({
            "Type": ["Accepted", "Declined"],
            "Orders": [
                safe_sum(filtered, "number_of_times_orders_accepted"),
                safe_sum(filtered, "number_of_times_orders_declined")
            ]
        })

        fig = px.bar(data, x="Type", y="Orders")
        fig.update_traces(marker_color=LIME)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# DELIVERY ANALYTICS
# ============================================================

elif page == "Delivery Analytics":

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Delivery Status", "Order delivery outcomes")

        data = filtered["delivery_status"].fillna("Unknown").value_counts().reset_index()
        data.columns = ["status", "count"]

        fig = px.pie(data, names="status", values="count", hole=0.6)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Orders by Region", "Delivery distribution")

        data = filtered["delivery_region"].fillna("Unknown").value_counts().reset_index()
        data.columns = ["region", "count"]

        fig = px.bar(data, x="region", y="count")
        fig.update_traces(marker_color=MINT)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    delivery_data = filtered.dropna(
        subset=["order_date", "shipping_date", "delivered_date"]
    ).copy()

    delivery_data["delivery_days"] = (
        delivery_data["delivered_date"] - delivery_data["order_date"]
    ).dt.days

    delivery_data = delivery_data[
        delivery_data["delivery_days"].between(0, 90)
    ]

    chart_title("Delivery Duration", "Days between order and delivery")

    fig = px.histogram(delivery_data, x="delivery_days", nbins=30)
    fig.update_traces(marker_color=LIME)
    fig = chart_theme(fig)

    st.plotly_chart(fig, use_container_width=True)

    chart_title("Shipping Charges", "Distribution of delivery charges")

    fig = px.histogram(filtered, x="delivery_charge", nbins=30)
    fig.update_traces(marker_color=TEAL)
    fig = chart_theme(fig)

    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAYMENT ANALYTICS
# ============================================================

elif page == "Payment Analytics":

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Payment Mode Distribution", "Orders by payment method")

        data = filtered["payment_mode"].fillna("Unknown").value_counts().reset_index()
        data.columns = ["payment", "count"]

        fig = px.pie(data, names="payment", values="count", hole=0.6)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Revenue by Payment Mode", "Payment method revenue")

        data = filtered.groupby("payment_mode")["revenue"].sum().reset_index()

        fig = px.bar(data, x="payment_mode", y="revenue")
        fig.update_traces(marker_color=LIME)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    chart_title("Average Order Value by Payment", "Revenue divided by order records")

    data = filtered.groupby("payment_mode")["revenue"].mean().reset_index()

    fig = px.bar(data, x="payment_mode", y="revenue")
    fig.update_traces(marker_color=MINT)
    fig = chart_theme(fig)

    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# CUSTOMER FEEDBACK
# ============================================================

elif page == "Customer Feedback":

    c1, c2 = st.columns(2)

    with c1:
        chart_title("Customer Feedback Distribution", "Feedback category counts")

        data = filtered["customer_feedback"].fillna("Unknown").value_counts().reset_index()
        data.columns = ["feedback", "count"]

        fig = px.bar(data, x="feedback", y="count")
        fig.update_traces(marker_color=LIME)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        chart_title("Feedback Composition", "Feedback category proportions")

        fig = px.pie(data, names="feedback", values="count", hole=0.6)
        fig = chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    chart_title("Feedback by Delivery Status", "Customer feedback and delivery")

    cross = pd.crosstab(
        filtered["delivery_status"],
        filtered["customer_feedback"]
    )

    fig = px.imshow(
        cross,
        text_auto=True,
        aspect="auto"
    )

    fig = chart_theme(fig, 450)
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# DATA EXPLORER
# ============================================================

elif page == "Data Explorer":

    st.subheader("Dataset Explorer")

    st.write(f"Rows: **{len(filtered):,}**")
    st.write(f"Columns: **{filtered.shape[1]}**")

    search = st.text_input("Search across dataset")

    display_data = filtered.copy()

    if search:
        mask = display_data.astype(str).apply(
            lambda row: row.str.contains(search, case=False, na=False)
        ).any(axis=1)

        display_data = display_data[mask]

    columns = st.multiselect(
        "Select columns",
        filtered.columns.tolist(),
        default=filtered.columns.tolist()
    )

    st.dataframe(
        display_data[columns],
        use_container_width=True,
        height=500
    )

    csv = display_data[columns].to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Filtered Data CSV",
        data=csv,
        file_name="ecommerce_filtered_data.csv",
        mime="text/csv"
    )

    st.subheader("Missing Values")

    missing = filtered.isnull().sum().reset_index()
    missing.columns = ["Column", "Missing Values"]
    missing["Missing %"] = (missing["Missing Values"] / len(filtered) * 100).round(2)

    st.dataframe(missing, use_container_width=True)

# ============================================================
# PREDICTIVE ANALYTICS
# ============================================================

elif page == "Predictive Analytics":

    st.subheader("Predictive Analytics")
    st.write("Machine learning predictions and revenue forecasting.")

    sales_tab, profit_tab, revenue_tab, delivery_tab = st.tabs([
        "Sales Prediction",
        "Profit Prediction",
        "Revenue Forecasting",
        "Delivery Prediction"
    ])

    # Common input features used by Sales, Profit and Delivery models

    numerical_features = [
        "age",
        "total_hours_spent_on_app",
        "number_of_times_ordered",
        "number_of_times_orders_accepted",
        "number_of_times_orders_declined",
        "product_real_price",
        "product_marketing_price",
        "quantity",
        "discount",
        "delivery_charge"
    ]

    categorical_features = [
        "gender",
        "product_subcategory",
        "delivery_region",
        "delivery_state",
        "payment_mode"
    ]

    # --------------------------------------------------------
    # SALES PREDICTION
    # --------------------------------------------------------

    with sales_tab:

        st.subheader("Sales Prediction")

        sales_model = load_model("sales_prediction_model.pkl")

        if sales_model is None:

            st.error("Sales prediction model file not found.")

        else:

            with st.form("sales_prediction_form"):

                st.write("Enter customer and product details.")

                input_values = {}

                c1, c2 = st.columns(2)

                with c1:

                    for feature in numerical_features[:5]:

                        default_value = float(
                            df[feature].median()
                        )

                        input_values[feature] = st.number_input(
                            feature.replace("_", " ").title(),
                            value=default_value
                        )

                    input_values["gender"] = st.selectbox(
                        "Gender",
                        sorted(df["gender"].dropna().unique())
                    )

                    input_values["product_subcategory"] = st.selectbox(
                        "Product Subcategory",
                        sorted(df["product_subcategory"].dropna().unique())
                    )

                    input_values["delivery_region"] = st.selectbox(
                        "Delivery Region",
                        sorted(df["delivery_region"].dropna().unique())
                    )

                with c2:

                    for feature in numerical_features[5:]:

                        default_value = float(
                            df[feature].median()
                        )

                        input_values[feature] = st.number_input(
                            feature.replace("_", " ").title(),
                            value=default_value
                        )

                    input_values["delivery_state"] = st.selectbox(
                        "Delivery State",
                        sorted(df["delivery_state"].dropna().unique())
                    )

                    input_values["payment_mode"] = st.selectbox(
                        "Payment Mode",
                        sorted(df["payment_mode"].dropna().unique())
                    )

                predict_sales = st.form_submit_button("Predict Sales")

            if predict_sales:

                input_df = pd.DataFrame([input_values])

                prediction = sales_model.predict(input_df)[0]

                st.success(
                    f"Predicted Sales: {money(prediction)}"
                )

    # --------------------------------------------------------
    # PROFIT PREDICTION
    # --------------------------------------------------------

    with profit_tab:

        st.subheader("Profit Prediction")

        profit_model = load_model("profit_prediction_model.pkl")

        if profit_model is None:

            st.error("Profit prediction model file not found.")

        else:

            with st.form("profit_prediction_form"):

                st.write("Enter customer and product details.")

                input_values = {}

                c1, c2 = st.columns(2)

                with c1:

                    for feature in numerical_features[:5]:

                        default_value = float(
                            df[feature].median()
                        )

                        input_values[feature] = st.number_input(
                            feature.replace("_", " ").title(),
                            value=default_value,
                            key="profit_" + feature
                        )

                    input_values["gender"] = st.selectbox(
                        "Gender",
                        sorted(df["gender"].dropna().unique()),
                        key="profit_gender"
                    )

                    input_values["product_subcategory"] = st.selectbox(
                        "Product Subcategory",
                        sorted(df["product_subcategory"].dropna().unique()),
                        key="profit_category"
                    )

                    input_values["delivery_region"] = st.selectbox(
                        "Delivery Region",
                        sorted(df["delivery_region"].dropna().unique()),
                        key="profit_region"
                    )

                with c2:

                    for feature in numerical_features[5:]:

                        default_value = float(
                            df[feature].median()
                        )

                        input_values[feature] = st.number_input(
                            feature.replace("_", " ").title(),
                            value=default_value,
                            key="profit_" + feature
                        )

                    input_values["delivery_state"] = st.selectbox(
                        "Delivery State",
                        sorted(df["delivery_state"].dropna().unique()),
                        key="profit_state"
                    )

                    input_values["payment_mode"] = st.selectbox(
                        "Payment Mode",
                        sorted(df["payment_mode"].dropna().unique()),
                        key="profit_payment"
                    )

                predict_profit = st.form_submit_button("Predict Profit")

            if predict_profit:

                input_df = pd.DataFrame([input_values])

                prediction = profit_model.predict(input_df)[0]

                st.success(
                    f"Predicted Profit: {money(prediction)}"
                )

    # --------------------------------------------------------
    # REVENUE FORECASTING
    # --------------------------------------------------------

    with revenue_tab:

        st.subheader("Revenue Forecasting")

        revenue_model = load_model("revenue_forecasting_model.pkl")

        if revenue_model is None:

            st.error("Revenue forecasting model file not found.")

        else:

            historical_revenue = (
                df.dropna(subset=["order_date", "revenue"])
                .set_index("order_date")["revenue"]
                .resample("MS")
                .sum()
            )

            future_revenue = revenue_model.forecast(12)

            forecast_df = pd.DataFrame({
                "Month": future_revenue.index,
                "Revenue": future_revenue.values,
                "Type": "Forecast"
            })

            historical_df = pd.DataFrame({
                "Month": historical_revenue.index,
                "Revenue": historical_revenue.values,
                "Type": "Historical"
            })

            combined_df = pd.concat(
                [historical_df, forecast_df],
                ignore_index=True
            )

            fig = px.line(
                combined_df,
                x="Month",
                y="Revenue",
                color="Type",
                markers=True
            )

            fig = chart_theme(fig, 450)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Future Revenue Forecast")

            display_forecast = forecast_df.copy()

            display_forecast["Month"] = (
                display_forecast["Month"].dt.strftime("%B %Y")
            )

            display_forecast["Revenue"] = (
                display_forecast["Revenue"].apply(money)
            )

            st.dataframe(
                display_forecast[["Month", "Revenue"]],
                use_container_width=True,
                hide_index=True
            )

    # --------------------------------------------------------
    # DELIVERY STATUS PREDICTION
    # --------------------------------------------------------

    with delivery_tab:

        st.subheader("Delivery Status Prediction")

        st.warning(
            "Experimental model: validation performance is limited. "
            "Predictions should not be treated as reliable delivery decisions."
        )

        delivery_model = load_model(
            "delivery_status_prediction_model.pkl"
        )

        if delivery_model is None:

            st.error("Delivery prediction model file not found.")

        else:

            with st.form("delivery_prediction_form"):

                st.write("Enter customer and product details.")

                input_values = {}

                c1, c2 = st.columns(2)

                with c1:

                    for feature in numerical_features[:5]:

                        default_value = float(
                            df[feature].median()
                        )

                        input_values[feature] = st.number_input(
                            feature.replace("_", " ").title(),
                            value=default_value,
                            key="delivery_" + feature
                        )

                    input_values["gender"] = st.selectbox(
                        "Gender",
                        sorted(df["gender"].dropna().unique()),
                        key="delivery_gender"
                    )

                    input_values["product_subcategory"] = st.selectbox(
                        "Product Subcategory",
                        sorted(df["product_subcategory"].dropna().unique()),
                        key="delivery_category"
                    )

                    input_values["delivery_region"] = st.selectbox(
                        "Delivery Region",
                        sorted(df["delivery_region"].dropna().unique()),
                        key="delivery_region"
                    )

                with c2:

                    for feature in numerical_features[5:]:

                        default_value = float(
                            df[feature].median()
                        )

                        input_values[feature] = st.number_input(
                            feature.replace("_", " ").title(),
                            value=default_value,
                            key="delivery_" + feature
                        )

                    input_values["delivery_state"] = st.selectbox(
                        "Delivery State",
                        sorted(df["delivery_state"].dropna().unique()),
                        key="delivery_state"
                    )

                    input_values["payment_mode"] = st.selectbox(
                        "Payment Mode",
                        sorted(df["payment_mode"].dropna().unique()),
                        key="delivery_payment"
                    )

                predict_delivery = st.form_submit_button(
                    "Predict Delivery Status"
                )

            if predict_delivery:

                input_df = pd.DataFrame([input_values])

                prediction = delivery_model.predict(input_df)[0]

                st.success(
                    f"Predicted Delivery Status: {prediction}"
                )

# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    INDIAN E-COMMERCE ANALYTICS
    • BUILT WITH PYTHON, PANDAS & STREAMLIT
</div>
""", unsafe_allow_html=True)
