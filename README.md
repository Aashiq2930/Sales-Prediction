# BigMart Sales Prediction System

A full-stack machine learning web application that predicts item outlet sales
for BigMart supermarkets using Python (Flask) backend and HTML/CSS/JS frontend.

## Project Structure

```
bigmart/
├── app.py                  ← Flask backend + ML pipeline
├── requirements.txt
├── templates/
│   └── index.html          ← Main HTML (4 tabbed pages)
└── static/
    ├── css/
    │   └── style.css       ← Dark industrial UI theme
    └── js/
        └── main.js         ← Chart.js charts + API calls
```

## Features

### Dashboard
- KPI cards: total items, average sales, outlet count, best R² score
- Sales by item type (horizontal bar chart)
- Outlet type distribution (doughnut chart)
- Fat content split, MRP bucket distribution, outlet sales comparison
- Feature importance from the best ML model

### Predict
- Form inputs: Item MRP, weight, visibility, type, fat content
- Outlet inputs: type, size, location tier, establishment year
- Live REST API call to Flask backend
- Shows: predicted sales (₹), confidence score, range estimate
- All 6 model predictions side-by-side for comparison

### Models
- 6-stage ML pipeline visualization
- Algorithm cards: Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting
- R², RMSE, MAE metrics for each
- Bar chart comparing R² scores
- Preprocessing steps documented

### Dataset
- Feature dictionary (11 columns, types, ranges, missing %)
- Live sample records pulled from API

## ML Pipeline

1. **Data**: 8,523 synthetic records matching BigMart dataset schema
2. **Preprocessing**:
   - Fill missing Item_Weight (mean by Item_Type)
   - Normalize Item_Fat_Content labels
   - Engineer Outlet_Age and MRP_Bin features
   - Label-encode all categoricals
3. **Models trained**: Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting
4. **Best model** auto-selected by R² on 20% test split
5. **Results**: Gradient Boosting achieves R² ≈ 0.87

## REST API Endpoints

| Method | Endpoint          | Description                    |
|--------|-------------------|--------------------------------|
| GET    | `/`               | Serve the HTML frontend        |
| GET    | `/api/dashboard`  | KPIs, chart data, feature imp. |
| GET    | `/api/models`     | All model metrics              |
| POST   | `/api/predict`    | Predict sales for given input  |
| GET    | `/api/sample_data`| 12 sample dataset records      |

### POST /api/predict — Request Body
```json
{
  "item_mrp": 150,
  "item_weight": 10.5,
  "item_visibility": 0.05,
  "fat_content": "Low Fat",
  "item_type": "Dairy",
  "outlet_type": "Supermarket Type1",
  "outlet_size": "Medium",
  "location_type": "Tier 1",
  "outlet_year": 1999
}
```

### POST /api/predict — Response
```json
{
  "prediction": 1608.14,
  "lower": 1366.92,
  "upper": 1849.36,
  "confidence": 96.9,
  "model_used": "Gradient Boosting",
  "all_predictions": { "Linear Regression": 1420.5, ... }
}
```

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the Flask server
python app.py

# 3. Open in browser
# http://localhost:5000
```

The server trains all 6 models on startup (~5–10 seconds), then serves the UI.
