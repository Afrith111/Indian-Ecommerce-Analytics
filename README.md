# 🛒 Indian E-Commerce Sales & Customer Analytics

An interactive data analytics and predictive modeling project developed using Python, Machine Learning and Streamlit.

## 📌 Project Overview

The **Indian E-Commerce Sales & Customer Analytics** project focuses on analyzing e-commerce business performance and customer purchasing behavior using approximately 40,000 records covering the period from 2019 to 2024.

The project combines Exploratory Data Analysis (EDA), data visualization, machine learning and time-series forecasting to identify business patterns and generate meaningful insights.

An interactive Streamlit dashboard brings together business analytics and predictive modeling in one application.

## 🎯 Project Objectives

- Analyze overall sales, revenue, cost and profit.
- Identify top-performing products and categories.
- Understand customer purchasing behavior.
- Analyze order patterns and customer activity.
- Explore delivery performance across regions and states.
- Understand customer payment preferences.
- Visualize business performance through interactive charts.
- Predict sales and profit using machine learning.
- Forecast monthly revenue using time-series analysis.
- Experiment with delivery status classification.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Scikit-learn | Machine learning |
| Statsmodels | Time-series forecasting |
| Joblib | Model saving and loading |
| Streamlit | Interactive web dashboard |
| Jupyter Notebook | Data analysis and model development |

## 📂 Project Structure

```text
IndianEcommerceAnalytics/
│
├── app/
│   ├── app.py
│   ├── components.py
│   └── style.css
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── sales_prediction_model.pkl
│   ├── profit_prediction_model.pkl
│   ├── revenue_forecasting_model.pkl
│   └── delivery_status_prediction_model.pkl
│
├── notebooks/
│   ├── Ecommerce_Analysis.ipynb
│   └── Ecommerce_Predictive_Analytics.ipynb
│
├── visuals/
│
├── .gitignore
└── README.md
```

## 📊 Dataset Information

The dataset contains approximately **40,000 records and 25 columns**.

**Dataset Period:** January 2019 – December 2024.

### Dataset Features

| Category | Columns |
|---|---|
| Customer Information | customer_id, gender, age |
| Customer Activity | total_hours_spent_on_app |
| Order Information | number_of_times_ordered, number_of_times_orders_accepted, number_of_times_orders_declined |
| Product Information | product_subcategory, product_real_price, product_marketing_price |
| Pricing Information | quantity, discount, delivery_charge |
| Customer Feedback | customer_feedback |
| Date Information | order_date, shipping_date, delivered_date |
| Delivery Information | delivery_status, delivery_region, delivery_state |
| Payment Information | payment_mode |
| Financial Information | sales, cost, revenue, profit |

## 🔍 Exploratory Data Analysis (EDA)

The project includes:

- Dataset structure and statistical analysis.
- Missing-value and duplicate analysis.
- Numerical and categorical data analysis.
- Sales and revenue distribution.
- Profit and cost analysis.
- Product category performance.
- Customer purchasing behavior.
- Delivery status analysis.
- Payment mode distribution.
- Correlation analysis.
- Monthly and yearly revenue trends.

## 📈 Data Visualization

Different visualization techniques are used to understand business patterns:

- Bar charts for product and category comparisons.
- Line charts for monthly and yearly trends.
- Pie and donut charts for categorical distributions.
- Histograms for numerical distributions.
- Box plots for data spread and outliers.
- Heatmaps for correlation analysis.
- Interactive Plotly visualizations.

## 🤖 Predictive Analytics

The project contains four predictive analytics components.

### 1. Sales Prediction

**Algorithm:** Random Forest Regression

The model predicts sales using customer, product, pricing, quantity, discount and order-related features.

| Evaluation Metric | Result |
|---|---:|
| MAE | 10,635.98 |
| RMSE | 47,389.94 |
| R² Score | 0.801 |

The model explains approximately 80.1% of the variation in sales on the test dataset.

**Important Features:**
- Quantity
- Product Marketing Price
- Product Real Price

### 2. Profit Prediction

**Algorithm:** Random Forest Regression

The model estimates profit using customer, product, pricing and order-related features.

| Evaluation Metric | Result |
|---|---:|
| MAE | 3,570.59 |
| RMSE | 8,141.01 |
| R² Score | 0.553 |

The model explains approximately 55.3% of the variation in profit on the test dataset.

**Important Features:**
- Product Marketing Price
- Quantity
- Product Real Price

### 3. Revenue Forecasting

**Algorithm:** Holt-Winters Exponential Smoothing

Monthly revenue data from January 2019 to December 2024 is used for time-series forecasting.

**Model Configuration:**
- Additive Trend
- Additive Seasonality
- Seasonal Period: 12 months

| Evaluation Metric | Result |
|---|---:|
| MAE | 896,121.55 |
| RMSE | 1,043,370.16 |
| MAPE | 7.8% |

The model was evaluated using 2024 data and subsequently fitted using the complete historical dataset to generate a 12-month forecast for January–December 2025.

### 4. Delivery Status Prediction

**Algorithm:** Random Forest Classification

The model experiments with classifying seven delivery categories:

- Delivered
- Undelivered
- Cancelled
- Pending
- Returned
- Delayed
- In Transit

**Test Accuracy:** 19.18%

**Note:** This model has limited predictive performance and performs worse than the majority-class baseline. It is included for experimental analysis and should not be considered reliable for operational delivery predictions.

## 🖥️ Interactive Streamlit Dashboard

The project includes an interactive dashboard with ten sections:

| Section | Description |
|---|---|
| Overview | Overall business performance and KPIs |
| Sales Analytics | Sales trends and performance |
| Product Analytics | Product and category analysis |
| Customer Insights | Customer characteristics and behavior |
| Order Behavior | Customer ordering patterns |
| Delivery Analytics | Delivery and regional performance |
| Payment Analytics | Payment method analysis |
| Customer Feedback | Customer feedback patterns |
| Data Explorer | Dataset exploration |
| Predictive Analytics | Sales, profit, revenue and delivery predictions |

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Afrith111/Indian-Ecommerce-Analytics.git
```

### Step 2: Navigate to the Project

```bash
cd Indian-Ecommerce-Analytics
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn statsmodels streamlit joblib
```

### Step 4: Run the Application

```bash
streamlit run app/app.py
```

### Step 5: Open the Dashboard

Open the local URL displayed in your terminal. Usually:

```text
http://localhost:8501
```

## 💾 Trained Models

The trained models are stored in the `models/` directory.

| Model File | Purpose |
|---|---|
| sales_prediction_model.pkl | Sales prediction |
| profit_prediction_model.pkl | Profit prediction |
| revenue_forecasting_model.pkl | Revenue forecasting |
| delivery_status_prediction_model.pkl | Experimental delivery classification |

The Streamlit dashboard loads these saved models to generate predictions.

## 💡 Key Insights

- Quantity and product pricing are important features for sales prediction.
- Product marketing price is the most influential feature in the profit prediction model.
- Monthly revenue patterns can be studied using seasonal forecasting.
- Customer, product, delivery and payment information provide useful business insights.
- Delivery status prediction has limited performance with the available dataset features.

## 🚀 Future Enhancements

- Improve predictive model performance.
- Explore additional machine learning algorithms.
- Integrate real-time e-commerce data.
- Develop advanced customer segmentation.
- Add automated business reports.
- Deploy the dashboard online.

## 🎓 Project Purpose

This project demonstrates the practical application of data analytics, data visualization, machine learning and time-series forecasting in the e-commerce domain.

It covers the complete workflow from data preprocessing and exploratory analysis to model development and interactive dashboard implementation.

## 👨‍💻 Author

**Developed by: Afrith**

GitHub: [Afrith111](https://github.com/Afrith111)

Project Repository: [Indian E-Commerce Analytics](https://github.com/Afrith111/Indian-Ecommerce-Analytics)

## 📜 License

This project is intended for educational and learning purposes. Dataset usage and redistribution must follow the original dataset's license and terms.
