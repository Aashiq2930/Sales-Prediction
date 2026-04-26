"""
BigMart Sales Prediction - Flask Backend
ML Pipeline: Data generation → Preprocessing → Random Forest → REST API
"""

import json
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ─────────────────────────────────────────────
# 1.  BIGMART DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
N = 8523

ITEM_TYPES = [
    "Dairy", "Soft Drinks", "Meat", "Fruits and Vegetables", "Household",
    "Baking Goods", "Snack Foods", "Frozen Foods", "Breakfast",
    "Health and Hygiene", "Hard Drinks", "Canned", "Breads",
    "Starchy Foods", "Others", "Seafood"
]
OUTLET_TYPES = ["Supermarket Type1", "Supermarket Type2", "Supermarket Type3", "Grocery Store"]
OUTLET_SIZES = ["Small", "Medium", "High"]
LOCATION_TYPES = ["Tier 1", "Tier 2", "Tier 3"]
FAT_CONTENT = ["Low Fat", "Regular"]
EST_YEARS = [1985, 1987, 1997, 1998, 1999, 2002, 2004, 2007, 2009, 2013]

def generate_dataset(n=N):
    item_type     = np.random.choice(ITEM_TYPES, n)
    fat_content   = np.random.choice(FAT_CONTENT, n, p=[0.65, 0.35])
    item_mrp      = np.round(np.random.uniform(31, 267, n), 2)
    item_weight   = np.round(np.random.uniform(4, 21.4, n), 2)
    # ~17% missing weights
    missing_mask  = np.random.random(n) < 0.17
    item_weight   = item_weight.astype(float)
    item_weight[missing_mask] = np.nan
    item_visibility = np.round(np.abs(np.random.normal(0.066, 0.05, n)), 4)

    outlet_type   = np.random.choice(OUTLET_TYPES, n, p=[0.65, 0.11, 0.06, 0.18])
    outlet_size   = []
    for ot in outlet_type:
        if ot == "Grocery Store":
            outlet_size.append("Small")
        elif ot == "Supermarket Type3":
            outlet_size.append("High")
        else:
            outlet_size.append(np.random.choice(["Small", "Medium", "High"], p=[0.3, 0.5, 0.2]))
    outlet_size = np.array(outlet_size)
    outlet_location = np.random.choice(LOCATION_TYPES, n)
    est_year = np.random.choice(EST_YEARS, n)

    # Realistic sales formula
    outlet_mult = {"Supermarket Type1": 1.2, "Supermarket Type2": 1.35,
                   "Supermarket Type3": 1.5, "Grocery Store": 0.55}
    size_mult   = {"Small": 0.9, "Medium": 1.0, "High": 1.15}
    loc_mult    = {"Tier 1": 1.1, "Tier 2": 1.0, "Tier 3": 0.95}

    sales = (
        item_mrp * np.array([outlet_mult[o] for o in outlet_type])
                 * np.array([size_mult[s] for s in outlet_size])
                 * np.array([loc_mult[l] for l in outlet_location])
                 * (1 - item_visibility * 1.5)
                 * (1 + (2024 - est_year) * 0.003)
                 * np.random.normal(8.0, 1.5, n)
    )
    sales = np.clip(sales, 33, 13086)

    df = pd.DataFrame({
        "Item_Weight": item_weight,
        "Item_Fat_Content": fat_content,
        "Item_Visibility": item_visibility,
        "Item_Type": item_type,
        "Item_MRP": item_mrp,
        "Outlet_Establishment_Year": est_year,
        "Outlet_Size": outlet_size,
        "Outlet_Location_Type": outlet_location,
        "Outlet_Type": outlet_type,
        "Item_Outlet_Sales": np.round(sales, 2)
    })
    return df

# ─────────────────────────────────────────────
# 2.  PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df):
    df = df.copy()

    # Fill missing Item_Weight with type mean
    df["Item_Weight"] = df.groupby("Item_Type")["Item_Weight"] \
                          .transform(lambda x: x.fillna(x.mean()))
    df["Item_Weight"].fillna(df["Item_Weight"].mean(), inplace=True)

    # Normalize fat content
    df["Item_Fat_Content"] = df["Item_Fat_Content"].replace(
        {"low fat": "Low Fat", "LF": "Low Fat", "reg": "Regular"}
    )

    # Feature engineering
    df["Outlet_Age"] = 2024 - df["Outlet_Establishment_Year"]
    df["MRP_Bin"] = pd.cut(df["Item_MRP"],
                           bins=[0, 68, 136, 204, 270],
                           labels=[0, 1, 2, 3]).astype(int)

    # Encode categoricals
    le = LabelEncoder()
    for col in ["Item_Fat_Content", "Item_Type", "Outlet_Size",
                "Outlet_Location_Type", "Outlet_Type"]:
        df[col] = le.fit_transform(df[col].astype(str))

    return df

# ─────────────────────────────────────────────
# 3.  TRAIN MODELS
# ─────────────────────────────────────────────
FEATURES = [
    "Item_Weight", "Item_Fat_Content", "Item_Visibility",
    "Item_Type", "Item_MRP", "Outlet_Age", "MRP_Bin",
    "Outlet_Size", "Outlet_Location_Type", "Outlet_Type"
]

print("⚙  Generating dataset …")
raw_df = generate_dataset()
proc_df = preprocess(raw_df)

X = proc_df[FEATURES]
y = proc_df["Item_Outlet_Sales"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

MODELS = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression":  Ridge(alpha=1.0),
    "Lasso Regression":  Lasso(alpha=1.0),
    "Decision Tree":     DecisionTreeRegressor(max_depth=6, random_state=42),
    "Random Forest":     RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, random_state=42),
}

model_results = {}
trained_models = {}

print("🚀 Training models …")
for name, model in MODELS.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2   = round(r2_score(y_test, preds), 4)
    rmse = round(np.sqrt(mean_squared_error(y_test, preds)), 2)
    mae  = round(mean_absolute_error(y_test, preds), 2)
    model_results[name] = {"r2": r2, "rmse": rmse, "mae": mae}
    trained_models[name] = model
    print(f"  {name}: R²={r2}  RMSE={rmse}  MAE={mae}")

# Best model = highest R²
best_name = max(model_results, key=lambda k: model_results[k]["r2"])
best_model = trained_models[best_name]
print(f"\n✅ Best model: {best_name} (R²={model_results[best_name]['r2']})")

# Feature importance (from best tree model)
feat_importances = {}
if hasattr(best_model, "feature_importances_"):
    for f, imp in zip(FEATURES, best_model.feature_importances_):
        feat_importances[f] = round(float(imp) * 100, 2)

# ─────────────────────────────────────────────
# 4.  HELPER ENCODERS FOR INFERENCE
# ─────────────────────────────────────────────
FAT_MAP      = {"Low Fat": 0, "Regular": 1}
TYPE_MAP     = {t: i for i, t in enumerate(sorted(ITEM_TYPES))}
SIZE_MAP     = {"High": 0, "Medium": 1, "Small": 2}
LOC_MAP      = {"Tier 1": 0, "Tier 2": 1, "Tier 3": 2}
OUTLET_MAP   = {"Grocery Store": 0, "Supermarket Type1": 1,
                "Supermarket Type2": 2, "Supermarket Type3": 3}

# ─────────────────────────────────────────────
# 5.  ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/dashboard")
def dashboard():
    """Summary stats for the dashboard page"""
    sales = raw_df["Item_Outlet_Sales"]
    by_type = raw_df.groupby("Item_Type")["Item_Outlet_Sales"].mean().round(2).to_dict()
    by_outlet = raw_df.groupby("Outlet_Type")["Item_Outlet_Sales"].mean().round(2).to_dict()
    fat_counts = raw_df["Item_Fat_Content"].value_counts().to_dict()
    outlet_counts = raw_df["Outlet_Type"].value_counts().to_dict()
    mrp_bins = pd.cut(raw_df["Item_MRP"], bins=[0,68,136,204,270],
                      labels=["₹0-68","₹68-136","₹136-204","₹204+"]).value_counts().to_dict()

    return jsonify({
        "kpis": {
            "total_items": int(len(raw_df)),
            "avg_sales": round(float(sales.mean()), 2),
            "num_outlets": int(raw_df["Outlet_Type"].nunique()),
            "best_r2": model_results[best_name]["r2"]
        },
        "sales_by_type": by_type,
        "sales_by_outlet": by_outlet,
        "fat_counts": fat_counts,
        "outlet_counts": outlet_counts,
        "mrp_bins": {str(k): int(v) for k, v in mrp_bins.items()},
        "feature_importance": feat_importances
    })

@app.route("/api/models")
def models_api():
    return jsonify({
        "results": model_results,
        "best": best_name
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json
    try:
        mrp    = float(data["item_mrp"])
        weight = float(data.get("item_weight") or X_train["Item_Weight"].mean())
        vis    = float(data["item_visibility"])
        fat    = FAT_MAP.get(data["fat_content"], 0)
        itype  = TYPE_MAP.get(data["item_type"], 0)
        yr     = int(data["outlet_year"])
        size   = SIZE_MAP.get(data["outlet_size"], 1)
        loc    = LOC_MAP.get(data["location_type"], 1)
        outlet = OUTLET_MAP.get(data["outlet_type"], 1)

        age    = 2024 - yr
        mrp_bin = min(int(mrp / 67.5), 3)

        row = pd.DataFrame([{
            "Item_Weight": weight, "Item_Fat_Content": fat,
            "Item_Visibility": vis, "Item_Type": itype,
            "Item_MRP": mrp, "Outlet_Age": age, "MRP_Bin": mrp_bin,
            "Outlet_Size": size, "Outlet_Location_Type": loc, "Outlet_Type": outlet
        }])

        pred = float(best_model.predict(row)[0])
        pred = max(pred, 33.0)

        # Confidence via all model agreement
        all_preds = [float(trained_models[m].predict(row)[0]) for m in trained_models]
        std_dev   = float(np.std(all_preds))
        confidence = round(max(50, 100 - (std_dev / pred * 100)), 1)

        return jsonify({
            "prediction": round(pred, 2),
            "lower": round(pred * 0.85, 2),
            "upper": round(pred * 1.15, 2),
            "confidence": confidence,
            "model_used": best_name,
            "all_predictions": {m: round(float(trained_models[m].predict(row)[0]), 2)
                                 for m in trained_models}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/api/sample_data")
def sample_data():
    sample = raw_df.head(12).copy()
    sample["Item_Weight"] = sample["Item_Weight"].round(2)
    return jsonify({"records": sample.to_dict(orient="records")})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
