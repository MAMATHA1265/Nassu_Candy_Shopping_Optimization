import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(page_title="Nassau Candy Shipping Optimization", layout="wide")
st.title("Nassau Candy Distributor: Factory Reallocation & Shipping Optimization")
st.write("Predictive lead-time modeling, route clustering, and factory reallocation simulator.")

# 1. Reference Data: Factory Coordinates & Product Mapping
FACTORIES = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.119140, -96.181150),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.117500, -89.971107),
}

PRODUCT_FACTORY_MAP = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Kazookles": "The Other Factory",
}

@st.cache_data
def load_and_prepare_data():
    csv_files = glob.glob("*.csv")
    df = pd.read_csv(csv_files[0])
    df.columns = df.columns.str.strip()
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True, errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Order Date", "Ship Date", "Product Name", "Region", "Ship Mode"]).copy()
    df["Lead_Time"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df = df[df["Lead_Time"] >= 0]

    # Map current factory
    df["Product_Clean"] = df["Product Name"].str.strip()
    df["Origin_Factory"] = df["Product_Clean"].map(PRODUCT_FACTORY_MAP).fillna("The Other Factory")
    df["Factory_Lat"] = df["Origin_Factory"].map(lambda f: FACTORIES[f][0])
    df["Factory_Lon"] = df["Origin_Factory"].map(lambda f: FACTORIES[f][1])
    return df

@st.cache_resource
def train_models(df):
    features = ["Product_Clean", "Origin_Factory", "Region", "Ship Mode"]
    X = df[features]
    y = df["Lead_Time"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), features)]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
    }

    results = []
    trained_pipelines = {}
    for name, reg in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", reg)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        results.append({"Model": name, "RMSE": round(rmse, 3), "MAE": round(mae, 3), "R2 Score": round(r2, 3)})
        trained_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values(by="RMSE")
    best_model_name = results_df.iloc[0]["Model"]
    return results_df, trained_pipelines[best_model_name], best_model_name

df = load_and_prepare_data()
eval_df, best_model, best_model_name = train_models(df)

# Sidebar Controls
st.sidebar.header("Factory Optimization Simulator")
products_list = sorted(df["Product_Clean"].unique().tolist())
selected_product = st.sidebar.selectbox("Select Product", products_list)
regions_list = sorted(df["Region"].unique().tolist())
selected_region = st.sidebar.selectbox("Select Destination Region", regions_list)
ship_modes = sorted(df["Ship Mode"].unique().tolist())
selected_ship_mode = st.sidebar.selectbox("Select Ship Mode", ship_modes)

current_factory = PRODUCT_FACTORY_MAP.get(selected_product, "The Other Factory")

# Simulate all factories for the selected product
sim_rows = []
for fac, (lat, lon) in FACTORIES.items():
    sample = pd.DataFrame([{
        "Product_Clean": selected_product,
        "Origin_Factory": fac,
        "Region": selected_region,
        "Ship Mode": selected_ship_mode
    }])
    pred_lt = best_model.predict(sample)[0]
    sim_rows.append({"Factory": fac, "Predicted Lead Time (Days)": round(pred_lt, 2), "Latitude": lat, "Longitude": lon})

sim_df = pd.DataFrame(sim_rows).sort_values(by="Predicted Lead Time (Days)")
best_factory = sim_df.iloc[0]["Factory"]
current_lt = sim_df[sim_df["Factory"] == current_factory]["Predicted Lead Time (Days)"].values[0]
best_lt = sim_df.iloc[0]["Predicted Lead Time (Days)"]
lt_reduction = ((current_lt - best_lt) / current_lt * 100) if current_lt > 0 else 0

prod_subset = df[df["Product_Clean"] == selected_product]
profit_margin = (prod_subset["Gross Profit"].sum() / prod_subset["Sales"].sum() * 100) if prod_subset["Sales"].sum() > 0 else 0
confidence_score = max(50.0, min(99.0, 100 - (eval_df.iloc[0]["MAE"] * 5)))

# Top KPI Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric("Current Factory", current_factory, f"{current_lt:.2f} Days")
k2.metric("Recommended Factory", best_factory, f"{best_lt:.2f} Days")
k3.metric("Lead Time Reduction (%)", f"{lt_reduction:.1f}%")
k4.metric("Profit Margin & Confidence", f"{profit_margin:.1f}%", f"Confidence: {confidence_score:.1f}%")

st.divider()

# Tabs for Simulation, Clustering, and Model Evaluation
tab1, tab2, tab3 = st.tabs(["What-If Scenario Analysis", "Route & Product Clustering", "ML Model Evaluation"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Predicted Lead Time Across Factories ({selected_product})")
        fig_sim = px.bar(
            sim_df,
            x="Factory",
            y="Predicted Lead Time (Days)",
            color="Factory",
            text_auto=True,
            title=f"Destination: {selected_region} | Mode: {selected_ship_mode}"
        )
        st.plotly_chart(fig_sim, use_container_width=True)

    with c2:
        st.subheader("Factory Locations Map")
        fig_map = px.scatter_geo(
            sim_df,
            lat="Latitude",
            lon="Longitude",
            hover_name="Factory",
            size=[20]*len(sim_df),
            color="Predicted Lead Time (Days)",
            scope="usa",
            title="US Factory Geographic Distribution"
        )
        st.plotly_chart(fig_map, use_container_width=True)

    st.subheader("Top-N Factory Reassignment Recommendations")
    st.dataframe(sim_df[["Factory", "Predicted Lead Time (Days)", "Latitude", "Longitude"]], use_container_width=True)

with tab2:
    st.subheader("Route & Product Performance Clustering (K-Means)")
    route_df = df.groupby(["Origin_Factory", "Region", "Product_Clean"], as_index=False).agg(
        Avg_Lead_Time=("Lead_Time", "mean"),
        Total_Orders=("Order ID", "nunique"),
        Total_Profit=("Gross Profit", "sum")
    )
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    route_df["Cluster"] = kmeans.fit_predict(route_df[["Avg_Lead_Time", "Total_Orders"]]).astype(str)
    fig_clust = px.scatter(
        route_df,
        x="Total_Orders",
        y="Avg_Lead_Time",
        color="Cluster",
        size="Total_Profit",
        hover_data=["Origin_Factory", "Region", "Product_Clean"],
        title="Route Congestion & Lead Time Clusters"
    )
    st.plotly_chart(fig_clust, use_container_width=True)

with tab3:
    st.subheader(f"Model Comparison (Active Best Model: {best_model_name})")
    st.dataframe(eval_df, use_container_width=True)
