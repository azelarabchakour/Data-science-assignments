# %%
#--------Task 1----------
#Using the dataset after preprocessing and scaling 
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

df=pd.read_excel('../Datasets/10_Life_Expectancy.xlsx')
df = df.dropna(subset=['Life expectancy'])

## THEN split our dataset
Y=df['Life expectancy']
X=df.drop(columns=['Life expectancy'])

## Applying feature engineering ideas
### This feature helps the model to know if the country has adults dying early or child survival crisis
X['Mortality_Ratio'] = X['Adult Mortality'] / (X['under-five deaths'] + 1)
### This feature helps the model to know the concentration/severity of the disease depending on the country population
X['Disease_Burden'] = X['HIV/AIDS'] / X['Population']

## Scale the columns that have outliers
skewed_cols = ['GDP', 'Population', 'Measles', 'infant deaths']
for col in skewed_cols:
    X[col] = np.log(X[col] + 1)

## Dropping unnecessary columns
X= X.drop(['Country', 'under-five deaths', 'thinness 5-9 years'], axis=1)

##encoding the one categorical column 'Status'
le = LabelEncoder()
X['Status'] = le.fit_transform(X['Status'])

### Try filling some copies with mean and median
###select only numerical columns(excluding status column)
num_cols = X.select_dtypes(include=[np.number]).columns
X_mean_try = X[num_cols].apply(lambda x: x.fillna(x.mean()), axis=0)
X_median_try = X[num_cols].apply(lambda x: x.fillna(x.median()), axis=0)
###doing the right method by filling the nan values while groupping by the status
for col in num_cols:
    X[col] = X.groupby('Status')[col].transform(lambda x: x.fillna(x.median()))

##Split the data to test(20%) and train(80%)
###random_state fixes the shuffling seed so we get the exact same split every time
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

###Using fit only on the training data so it won't memorize the min and max of the test data to not leak it!!
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# %%
##---Question 1-----
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import  GridSearchCV
import xgboost as xgb
import catboost as cb
import lightgbm as lgb

##Construct base models
models = {
    "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
    "XGBoost": xgb.XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
    "CatBoost": cb.CatBoostRegressor(random_seed=42, verbose=0),
    "LightGBM": lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
}



# %%
#-------Question 2-------

##Define the hyperparameter grid to test for each model(GridSearch)
param_grids = {
    "Random Forest": {
        "n_estimators": [100, 200], ##Number of trees
        "max_depth": [None, 15, 25],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", None]  ##How many columns to see
    },
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1],   ##step size of each tree correction
        "subsample": [0.8, 1.0]
    },
    "CatBoost": {
        "iterations": [300, 500],  #also number of trees
        "depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1]
    },
    "LightGBM": {
        "n_estimators": [100, 200],
        "max_depth": [-1, 10, 15],      ##-1 means None
        "num_leaves": [31, 50],     ##max number of end-leaves a tree can have
        "learning_rate": [0.05, 0.1]
    }
}

##Run GridSearchCV for each model from Question 1 and we save the best parameters
best_params = {}

for name, model in models.items():
    print(f"Tuning {name}...")
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        cv=5,
        scoring="r2"
    )
    grid_search.fit(X_train_scaled, Y_train)
    
    # Save the winning dictionary of parameters
    best_params[name] = grid_search.best_params_
    
    print(f"=== {name} ===")
    print("Best Parameters:", grid_search.best_params_)
    print(f"Best GridSearch CV R²: {grid_search.best_score_:.4f}\n")

# %%
# ---- Question 2 (Part 2): 5-Fold Cross-Validation Evaluation --------
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

## Create the 5 disjoint folds (same split settings as Assignment 1)
kf = KFold(n_splits=5, random_state=42, shuffle=True)

## Create storage dictionaries for Train and Test metrics across the 5 folds
model_names = list(models.keys())
metrics_a2 = {
    name: {
        "r2_train": [], "r2_test": [],
        "mse_train": [], "mse_test": [],
        "rmse_train": [], "rmse_test": [],
        "mae_train": [], "mae_test": []
    }
    for name in model_names
}

# Placeholder to save Fold 1 test predictions (we will need this in Question 3 & 5)
fold1_preds = None

## Loop through each of the 5 folds
for fold_num, (train_idx, test_idx) in enumerate(kf.split(X), 1):
    # Select rows by position using .iloc
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    Y_tr, Y_te = Y.iloc[train_idx], Y.iloc[test_idx]

    # Fit a fresh MinMaxScaler ONLY on the 4 training folds
    scaler_kf = MinMaxScaler()
    X_tr_sc = scaler_kf.fit_transform(X_tr)
    X_te_sc = scaler_kf.transform(X_te)

    # Create fresh models using the winning hyperparameters from Part A (** unpacks the dict!)
    tuned_models_fold = {
        "Random Forest": RandomForestRegressor(**best_params["Random Forest"], random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(**best_params["XGBoost"], random_state=42, n_jobs=-1, verbosity=0),
        "CatBoost": cb.CatBoostRegressor(**best_params["CatBoost"], random_seed=42, verbose=0),
        "LightGBM": lgb.LGBMRegressor(**best_params["LightGBM"], random_state=42, n_jobs=-1, verbose=-1)
    }

    # On Fold 1, start the prediction table with the real test values
    if fold_num == 1:
        fold1_preds = pd.DataFrame({"Real Values": Y_te}, index=Y_te.index)

    # Train and evaluate all 4 tuned models on the current fold
    for name, model in tuned_models_fold.items():
        model.fit(X_tr_sc, Y_tr)
        pred_tr = model.predict(X_tr_sc)
        pred_te = model.predict(X_te_sc)

        # Save all 4 metrics (R², MSE, RMSE, MAE) for both Train and Test
        metrics_a2[name]["r2_train"].append(r2_score(Y_tr, pred_tr))
        metrics_a2[name]["r2_test"].append(r2_score(Y_te, pred_te))
        metrics_a2[name]["mse_train"].append(mean_squared_error(Y_tr, pred_tr))
        metrics_a2[name]["mse_test"].append(mean_squared_error(Y_te, pred_te))
        metrics_a2[name]["rmse_train"].append(np.sqrt(mean_squared_error(Y_tr, pred_tr)))
        metrics_a2[name]["rmse_test"].append(np.sqrt(mean_squared_error(Y_te, pred_te)))
        metrics_a2[name]["mae_train"].append(mean_absolute_error(Y_tr, pred_tr))
        metrics_a2[name]["mae_test"].append(mean_absolute_error(Y_te, pred_te))

        # Save Fold 1 test predictions for Question 3 and Question 5
        if fold_num == 1:
            fold1_preds[name] = pred_te

## Display the fold-by-fold Test R² table and average R²
df_r2_folds = pd.DataFrame(
    {name: metrics_a2[name]["r2_test"] for name in model_names},
    index=[f"Fold {i}" for i in range(1, 6)]
)
print("--- 5-Fold Cross-Validation Test R² (Each Fold) ---")
display(df_r2_folds)

print("\n--- Average Test R² Across 5 Folds ---")
print(df_r2_folds.mean().sort_values(ascending=False))

# %% [markdown]
# - **GridSearchCV Tuning (Training Set):** **XGBoost** achieved the highest GridSearch CV R² (`0.9612`), followed closely by **CatBoost (`0.9606`)**, **LightGBM (`0.9600`)**, and **Random Forest (`0.9582`)**.
# - **5-Fold Cross-Validation Ranking (Average Test R²):** **XGBoost** ranks 1st overall (`0.9665`), followed by **LightGBM (`0.9648`)**, **CatBoost (`0.9644`)**, and **Random Forest (`0.9626`)**.
# - **Fold-by-Fold Behavior:** Fold 1 and Fold 5 were the easiest splits (peaking at `0.9710` for XGBoost on Fold 1 and `0.9694` for LightGBM on Fold 5), while Fold 3 was the hardest split for all four models (`0.9558`–`0.9626`).

# %%
# ----- Question 3: Prediction Results DataFrame (Fold 1 Test Set) --------

##Create a clean copy of our saved Fold 1 predictions from Question 2 (Part B)
pred_df = fold1_preds.copy()

##Verify the dimensions and column names (should be 586 rows x 5 columns)
print("Predictions DataFrame shape:", pred_df.shape)
print("Columns:", list(pred_df.columns))

##Output the first 15 rows, rounded to 2 decimal places for readability
display(pred_df.head(15).round(2))

##Quick summary statistics to compare the predicted distributions vs. real values
display(pred_df.describe().round(2))



# %% [markdown]
# -Very close overall fit: Across all 586 test observations, the predicted means (69.56–69.61 years) and medians (72.53–72.65 years) are almost identical to the real data (mean 69.53, median 72.50), differing by at most 0.08 years on average.
# 
# -High row-by-row accuracy: For typical countries (like Index 29, 67, 73, 80, 87), all 4 models predict within 0.1 to 1.2 years of the true life expectancy.
# 
# -Slight difficulty on extremes: All 4 models have slightly larger errors on very low values (e.g., Index 63, where the real value is 45.3 but predictions range from 49.04 to 51.51) and slightly underpredict the highest maximum (84.95–85.57 vs. the real max of 88.00), which is normal for tree-based models because they average values inside leaves. LightGBM matched the true minimum (42.21 vs. 42.30) and median (72.53 vs. 72.50) most closely.

# %%
# ----- Question 4: Metric DataFrames & Comparing All 8 Models --------
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

##Prepare storage for the 4 Assignment 1 models (same structure as metrics_a2)
a1_names = ["Linear Regression", "Decision Tree", "SVM", "KNN"]
metrics_a1 = {
    name: {
        "r2_train": [], "r2_test": [],
        "mse_train": [], "mse_test": [],
        "rmse_train": [], "rmse_test": [],
        "mae_train": [], "mae_test": []
    }
    for name in a1_names
}

## Evaluate the 4 Assignment 1 optimal models on the EXACT same 5 folds (kf)
for train_idx, test_idx in kf.split(X):
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    Y_tr, Y_te = Y.iloc[train_idx], Y.iloc[test_idx]

    # Scale using only the training folds
    scaler_kf = MinMaxScaler()
    X_tr_sc = scaler_kf.fit_transform(X_tr)
    X_te_sc = scaler_kf.transform(X_te)

    # Optimal Assignment 1 models (with the best parameters you found in Assignment 1)
    a1_models_fold = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=None, min_samples_split=10, random_state=42),
        "SVM": SVR(C=100, gamma='scale'),
        "KNN": KNeighborsRegressor(n_neighbors=5, weights='distance')
    }

    for name, model in a1_models_fold.items():
        model.fit(X_tr_sc, Y_tr)
        pred_tr = model.predict(X_tr_sc)
        pred_te = model.predict(X_te_sc)

        metrics_a1[name]["r2_train"].append(r2_score(Y_tr, pred_tr))
        metrics_a1[name]["r2_test"].append(r2_score(Y_te, pred_te))
        metrics_a1[name]["mse_train"].append(mean_squared_error(Y_tr, pred_tr))
        metrics_a1[name]["mse_test"].append(mean_squared_error(Y_te, pred_te))
        metrics_a1[name]["rmse_train"].append(np.sqrt(mean_squared_error(Y_tr, pred_tr)))
        metrics_a1[name]["rmse_test"].append(np.sqrt(mean_squared_error(Y_te, pred_te)))
        metrics_a1[name]["mae_train"].append(mean_absolute_error(Y_tr, pred_tr))
        metrics_a1[name]["mae_test"].append(mean_absolute_error(Y_te, pred_te))

## Merge Assignment 1 and Assignment 2 dictionaries into one dictionary of all 8 models
all_metrics = {**metrics_a1, **metrics_a2}

## Build 1 DataFrame per metric (Rows = 8 models, Columns = Training & Test mean across 5 folds)
df_r2 = pd.DataFrame(
    {name: [np.mean(d["r2_train"]), np.mean(d["r2_test"])] for name, d in all_metrics.items()},
    index=["Training", "Test"]
).T

df_mse = pd.DataFrame(
    {name: [np.mean(d["mse_train"]), np.mean(d["mse_test"])] for name, d in all_metrics.items()},
    index=["Training", "Test"]
).T

df_rmse = pd.DataFrame(
    {name: [np.mean(d["rmse_train"]), np.mean(d["rmse_test"])] for name, d in all_metrics.items()},
    index=["Training", "Test"]
).T

df_mae = pd.DataFrame(
    {name: [np.mean(d["mae_train"]), np.mean(d["mae_test"])] for name, d in all_metrics.items()},
    index=["Training", "Test"]
).T

## Output all DataFrames sorted from BEST to WORST on the Test set
print("--- 1. R² Score (Higher is Better) ---")
display(df_r2.sort_values(by="Test", ascending=False).round(4))

print("\n--- 2. MSE (Lower is Better) ---")
display(df_mse.sort_values(by="Test", ascending=True).round(4))

print("\n--- 3. RMSE (Lower is Better) ---")
display(df_rmse.sort_values(by="Test", ascending=True).round(4))

print("\n--- 4. MAE (Lower is Better) ---")
display(df_mae.sort_values(by="Test", ascending=True).round(4))

# %% [markdown]
# -Best Model Overall: XGBoost ranks 1st across all four test metrics (R² = 0.9665, MSE = 3.0324, RMSE = 1.7377, MAE = 1.0740), followed closely by LightGBM (R² = 0.9648, MSE = 3.1942).
# 
# -Assignment 2 vs. Assignment 1: All 4 new ensemble models outperform all 4 Assignment 1 models—XGBoost cuts Test MSE nearly in half compared to Assignment 1's best model (SVM, R² = 0.9336, MSE = 6.0092).
# 
# -Metric Difference (3rd vs. 4th): CatBoost beats Random Forest on R² (0.9644 vs. 0.9626), MSE, and RMSE (fewer large outlier errors), while Random Forest slightly beats CatBoost on MAE (1.1549 vs. 1.1796).
# 
# -Generalization: The ensemble models show small, healthy train–test gaps, whereas Decision Tree and KNN overfitted more heavily and Linear Regression (R² = 0.8226) underfitted.

# %%
# ------ Question 5: Parity Plots for the 4 New Models (Plotly) --------
import plotly.graph_objects as go
from plotly.subplots import make_subplots

##List of the 4 newly created ensemble models
new_models = ["Random Forest", "XGBoost", "CatBoost", "LightGBM"]

# Create a 2x2 grid of subplots (like plt.subplots in Matplotlib)
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[f"Parity Plot: {name}" for name in new_models],
    horizontal_spacing=0.1,
    vertical_spacing=0.15
)

# Grid coordinates (row, col) and distinct colors for each of the 4 plots
positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]

# Loop through each model and draw its scatter points + ideal 45-degree line
for (r, c), name, color in zip(positions, new_models, colors):
    y_actual = pred_df["Real Values"]
    y_pred = pred_df[name]
    
    # Find the overall min and max so the red reference line covers the full range
    min_val = min(y_actual.min(), y_pred.min())
    max_val = max(y_actual.max(), y_pred.max())
    
    # Add the scatter dots (Actual vs. Predicted)
    fig.add_trace(
        go.Scatter(
            x=y_actual,
            y=y_pred,
            mode="markers",
            name=name,
            marker=dict(color=color, opacity=0.5, size=6),
            hovertemplate="Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
            showlegend=False
        ),
        row=r, col=c
    )
    
    # Add the red dashed 45-degree perfect-fit line (Predicted = Actual)
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            line=dict(color="red", dash="dash", width=2),
            showlegend=False
        ),
        row=r, col=c
    )
    
    # Label the X and Y axes of this specific subplot
    fig.update_xaxes(title_text="Actual Life Expectancy (Years)", row=r, col=c)
    fig.update_yaxes(title_text="Predicted Life Expectancy (Years)", row=r, col=c)

# Style the overall figure layout and display it
fig.update_layout(
    title_text="Parity Plots for Newly Created Ensemble Models (Fold 1 Test Set)",
    height=750,
    width=1000,
    template="plotly_white"
)

fig.show()

# %% [markdown]
# - **Tight, Unbiased Fit Along the 45° Line:** All four ensemble models cluster closely and symmetrically around the red ideal fit line (`Predicted = Actual`) across the full range (`42`–`88` years)—much tighter than the Assignment 1 models—with **XGBoost** and **LightGBM** showing the narrowest spread.
# - **Few Shared Outliers:** Only a small handful of points fall noticeably off the diagonal across all four plots, along with slight underprediction near the top end (`~85–88` years), caused by the same extreme WHO dataset anomalies identified in Assignment 1.
# 

# %%
# -------Question 6: Top 3 Best Models by Test R² (Plotly Bar Plot) --------
import plotly.express as px

# Sort all 8 models from highest to lowest Test R² and take the Top 3
top_3_df = df_r2["Test"].sort_values(ascending=False).head(3).reset_index()
top_3_df.columns = ["Model", "Test R²"]

# Save the 3 model names in a list (we will reuse this directly in Task 3 Dashboard!)
top_3_models = top_3_df["Model"].tolist()
print("Top 3 Best Models:", top_3_models)
display(top_3_df.round(4))

#  Build the Plotly Bar Plot
fig_top3 = px.bar(
    top_3_df,
    x="Model",
    y="Test R²",
    color="Model",
    text_auto=".4f",
    title="Top 3 Best Regression Models (5-Fold CV Test R²)",
    template="plotly_white"
)

# Place the exact R² numbers neatly above each bar
fig_top3.update_traces(textposition="outside")

# Zoom the Y-axis so the small differences between the top 3 bars are clearly visible
y_min = top_3_df["Test R²"].min() - 0.01
y_max = min(1.0, top_3_df["Test R²"].max() + 0.005)

fig_top3.update_layout(
    yaxis_range=[y_min, y_max],
    xaxis_title="Selected Models",
    yaxis_title="Mean Test R² Score (5-Fold CV)",
    showlegend=False,
    height=500,
    width=750
)

fig_top3.show()

# %% [markdown]
# - **Selected Top 3 Models:** Based on 5-Fold Cross-Validation Test R² across all 8 models, the top 3 regression models are **XGBoost (`0.9665`)**, **LightGBM (`0.9648`)**, and **CatBoost (`0.9644`)**.
# - **Visual Takeaway:** All three winners are gradient boosting ensembles performing very closely (`LightGBM` is `-0.0017` and `CatBoost` is `-0.0021` behind `XGBoost`). These three models are used to build the interactive dashboard in Task 3.

# %%


# %%
# -------- Task 3: Interactive Regression Dashboard (Dash) --------
from dash import Dash, dcc, html, dash_table, Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

# ==============================================================================
# PART 1: PREPARE STATIC DATA FOR PAGE 1 (DATA HEAD & COLUMN DESCRIPTIONS)
# ==============================================================================
# Combine pre-processed features X and target Y to display the first 10 rows
preprocessed_df = pd.concat([X, Y], axis=1)
data_head_df = preprocessed_df.head(10).round(3).reset_index().rename(columns={"index": "Data ID"})

# Short description of every column in the pre-processed dataset
col_descriptions = [
    ("Year", "Discrete (int)", "Year the record was collected (2000–2015)."),
    ("Status", "Binary (encoded)", "Country development status: 0 = Developed, 1 = Developing."),
    ("Adult Mortality", "Continuous", "Probability of dying between ages 15–60 per 1,000 population."),
    ("infant deaths", "Continuous (log)", "Log-transformed ln(x+1) infant deaths per 1,000 live births."),
    ("Alcohol", "Continuous", "Per-capita alcohol consumption (liters of pure alcohol)."),
    ("percentage expenditure", "Continuous", "Health expenditure as a percentage of GDP per capita."),
    ("Hepatitis B", "Continuous", "Hepatitis B immunization coverage among 1-year-olds (%)."),
    ("Measles", "Continuous (log)", "Log-transformed ln(x+1) reported Measles cases per 1,000."),
    ("BMI", "Continuous", "Average Body Mass Index of the entire population."),
    ("Polio", "Continuous", "Polio immunization coverage among 1-year-olds (%)."),
    ("Total expenditure", "Continuous", "Government health spending as % of total government spending."),
    ("Diphtheria", "Continuous", "Diphtheria immunization coverage among 1-year-olds (%)."),
    ("HIV/AIDS", "Continuous", "Deaths per 1,000 live births due to HIV/AIDS (ages 0–4)."),
    ("GDP", "Continuous (log)", "Log-transformed ln(x+1) Gross Domestic Product per capita (USD)."),
    ("Population", "Continuous (log)", "Log-transformed ln(x+1) total population of the country."),
    ("thinness  1-19 years", "Continuous", "Prevalence of thinness among children/adolescents aged 10–19 (%)."),
    ("Income composition of resources", "Continuous", "Human Development Index (HDI) income component (0 to 1)."),
    ("Schooling", "Continuous", "Average number of years of schooling."),
    ("Mortality_Ratio", "Engineered", "Adult Mortality / (under-five deaths + 1) — age mortality ratio."),
    ("Disease_Burden", "Engineered", "HIV/AIDS / Population — population-adjusted disease severity."),
    ("Life expectancy (Target)", "Continuous (Target)", "Target variable: Expected lifespan in years (36.3–89.0).")
]
desc_df = pd.DataFrame(col_descriptions, columns=["Column Name", "Type", "Description"])

# Lookup dictionary for the 2 allowed metrics (Variant 7: R² + RMSE)
metric_tables = {
    "R²": df_r2,
    "RMSE": df_rmse
}

# ==============================================================================
# PART 2: INITIALIZE DASH APP & DEFINE LAYOUT (WHAT APPEARS ON SCREEN)
# ==============================================================================
app = Dash(__name__)

app.layout = html.Div(
    style={"fontFamily": "Arial, sans-serif", "maxWidth": "1200px", "margin": "0 auto", "padding": "20px"},
    children=[
        # Item 1: Dashboard Title with Dataset Name
        html.H1(
            "Regression Dashboard — WHO Life Expectancy Dataset (10_Life_Expectancy.xlsx)",
            style={"textAlign": "center", "color": "#1f3a5f", "marginBottom": "5px"}
        ),

        # Item 2: Team Members Text Field
        html.Div(
            "Team Members: Majdouline Sarsif (Matriculation No: 607421)  |  Az-El-Arab Chakour (Matriculation No: 607257)",
            style={
                "textAlign": "center",
                "backgroundColor": "#eef3f8",
                "padding": "10px",
                "borderRadius": "6px",
                "fontWeight": "bold",
                "marginBottom": "20px",
                "color": "#2c3e50"
            }
        ),

        # Item 3: Common Control Elements (Radio Buttons + MultipleDropdown)
        html.Div(
            style={
                "display": "flex",
                "justifyContent": "space-between",
                "gap": "20px",
                "backgroundColor": "#f9f9f9",
                "padding": "15px",
                "border": "1px solid #ddd",
                "borderRadius": "8px",
                "marginBottom": "15px"
            },
            children=[
                # Item 3a (Variant 7): Radio Buttons to select 1 of the 3 best models
                html.Div(
                    style={"flex": "1"},
                    children=[
                        html.Label("Select Model (Top 3 Best Regression Models):", style={"fontWeight": "bold"}),
                        dcc.RadioItems(
                            id="model-selector",
                            options=[{"label": f" {m}", "value": m} for m in top_3_models],
                            value=top_3_models[0],  # Default to #1 model (XGBoost)
                            inline=True,
                            style={"marginTop": "8px"},
                            inputStyle={"marginRight": "5px", "marginLeft": "15px"}
                        )
                    ]
                ),

                # Item 3b (Variant 7): MultipleDropdown to choose performance metrics (R² & RMSE)
                html.Div(
                    style={"flex": "1"},
                    children=[
                        html.Label("Select Performance Metrics (5-Fold CV):", style={"fontWeight": "bold"}),
                        dcc.Dropdown(
                            id="metric-selector",
                            options=[
                                {"label": "R² (Coefficient of Determination)", "value": "R²"},
                                {"label": "RMSE (Root Mean Squared Error)", "value": "RMSE"}
                            ],
                            value=["R²", "RMSE"],  # Both selected by default
                            multi=True,
                            style={"marginTop": "6px"}
                        )
                    ]
                )
            ]
        ),

        # Item 4: Output Element displaying tuned hyperparameters for the selected model
        html.Div(
            id="hyperparams-output",
            style={
                "backgroundColor": "#fff8e6",
                "border": "1px solid #f0d58c",
                "borderRadius": "8px",
                "padding": "12px 16px",
                "marginBottom": "20px"
            }
        ),

        # Item 5: Tabs Element (Variant 7 Order: Page 2 = Forecasts, Page 3 = Performance)
        dcc.Tabs(
            id="dashboard-tabs",
            value="tab-1",
            children=[
                dcc.Tab(label="Page 1: Data Overview", value="tab-1"),
                dcc.Tab(label="Page 2: Forecasts", value="tab-2"),
                dcc.Tab(label="Page 3: Performance", value="tab-3"),
                dcc.Tab(label="Page 4: Parity Plot", value="tab-4")
            ]
        ),

        # Container where the active tab's content is dynamically rendered
        html.Div(id="tab-content", style={"padding": "20px", "border": "1px solid #ddd", "borderTop": "none"})
    ]
)

# ==============================================================================
# PART 3: CALLBACKS (MAKING THE DASHBOARD INTERACTIVE)
# ==============================================================================

# Callback 1: Update Item 4 (Hyperparameters box) whenever the Radio Button changes
@app.callback(
    Output("hyperparams-output", "children"),
    Input("model-selector", "value")
)
def update_hyperparams(selected_model):
    params = best_params[selected_model]
    params_text = ",  ".join([f"{k} = {v}" for k, v in params.items()])
    return [
        html.Span(f"Tuned Hyperparameters for {selected_model}: ", style={"fontWeight": "bold", "color": "#8a5a00"}),
        html.Span(params_text, style={"fontFamily": "monospace", "fontSize": "14px"})
    ]


# Callback 2: Update the Active Tab Content whenever Tab, Model, or Metrics change
@app.callback(
    Output("tab-content", "children"),
    Input("dashboard-tabs", "value"),
    Input("model-selector", "value"),
    Input("metric-selector", "value")
)
def render_tab_content(active_tab, selected_model, selected_metrics):

    # --- PAGE 1: Head of Pre-processed Data + Column Descriptions ---
    if active_tab == "tab-1":
        return html.Div([
            html.H3("Pre-processed Dataset (First 10 Rows)"),
            dash_table.DataTable(
                data=data_head_df.to_dict("records"),
                columns=[{"name": str(c), "id": str(c)} for c in data_head_df.columns],
                style_table={"overflowX": "auto", "marginBottom": "25px"},
                style_header={"backgroundColor": "#1f3a5f", "color": "white", "fontWeight": "bold"},
                style_cell={"textAlign": "center", "padding": "6px", "fontSize": "13px"}
            ),
            html.H3("Feature & Target Descriptions"),
            dash_table.DataTable(
                data=desc_df.to_dict("records"),
                columns=[{"name": c, "id": c} for c in desc_df.columns],
                style_table={"overflowX": "auto"},
                style_header={"backgroundColor": "#1f3a5f", "color": "white", "fontWeight": "bold"},
                style_cell={"textAlign": "left", "padding": "6px", "fontSize": "13px"}
            )
        ])

    # --- PAGE 2 (Variant 7): Forecasts Table Ordered by Decreasing Error ---
    elif active_tab == "tab-2":
        # Compute true, forecasted, and absolute error on Fold 1 test set
        abs_err = (pred_df["Real Values"] - pred_df[selected_model]).abs()
        forecast_df = pd.DataFrame({
            "Data ID": pred_df.index,
            "True value": pred_df["Real Values"].round(2),
            "Forecasted value": pred_df[selected_model].round(2),
            "Absolute error": abs_err.round(2)
        })
        # Sort in decreasing order of absolute error (largest errors first)
        forecast_df = forecast_df.sort_values(by="Absolute error", ascending=False)

        return html.Div([
            html.H3(f"Fold 1 Test Forecasts — {selected_model} (Ordered by Decreasing Error)"),
            html.P(f"Showing all {len(forecast_df)} test observations indexed by their original Dataset ID."),
            dash_table.DataTable(
                data=forecast_df.to_dict("records"),
                columns=[{"name": c, "id": c} for c in forecast_df.columns],
                page_size=15,
                style_header={"backgroundColor": "#1f3a5f", "color": "white", "fontWeight": "bold"},
                style_cell={"textAlign": "center", "padding": "7px", "fontSize": "14px"},
                style_data_conditional=[
                    {"if": {"row_index": "odd"}, "backgroundColor": "#f4f7fa"}
                ]
            )
        ])

    # --- PAGE 3 (Variant 7): 5-Fold CV Performance Table + Bar Plots ---
    elif active_tab == "tab-3":
        if not selected_metrics:
            return html.Div(
                "Please select at least one performance metric from the dropdown above.",
                style={"color": "red", "fontWeight": "bold", "padding": "20px"}
            )

        # Build the Training vs. Test performance table for the selected model & metrics
        rows = []
        for m in selected_metrics:
            tbl = metric_tables[m]
            rows.append({
                "Metric": m,
                "Training Set (5-Fold CV)": round(tbl.loc[selected_model, "Training"], 4),
                "Test Set (5-Fold CV)": round(tbl.loc[selected_model, "Test"], 4)
            })
        perf_table_df = pd.DataFrame(rows)

        # Build side-by-side Plotly Bar Plots (2 bars per metric: Training vs. Test)
        fig_perf = make_subplots(
            rows=1,
            cols=len(selected_metrics),
            subplot_titles=[f"{m} — Training vs. Test ({selected_model})" for m in selected_metrics]
        )

        for col_idx, m in enumerate(selected_metrics, 1):
            tbl = metric_tables[m]
            tr_val = tbl.loc[selected_model, "Training"]
            te_val = tbl.loc[selected_model, "Test"]

            fig_perf.add_trace(
                go.Bar(
                    x=["Training Set", "Test Set"],
                    y=[tr_val, te_val],
                    text=[f"{tr_val:.4f}", f"{te_val:.4f}"],
                    textposition="outside",
                    marker_color=["#1f77b4", "#ff7f0e"],
                    width=0.45,
                    showlegend=False
                ),
                row=1, col=col_idx
            )
            fig_perf.update_yaxes(title_text=m, row=1, col=col_idx)
            # Add slightly extra headroom so the text label above the tallest bar never clips
            fig_perf.update_yaxes(range=[0, max(tr_val, te_val) * 1.18], row=1, col=col_idx)

        fig_perf.update_layout(height=420, template="plotly_white")

        return html.Div([
            html.H3(f"5-Fold Cross-Validation Performance — {selected_model}"),
            dash_table.DataTable(
                data=perf_table_df.to_dict("records"),
                columns=[{"name": c, "id": c} for c in perf_table_df.columns],
                style_table={"width": "60%", "marginBottom": "25px"},
                style_header={"backgroundColor": "#1f3a5f", "color": "white", "fontWeight": "bold"},
                style_cell={"textAlign": "center", "padding": "8px", "fontSize": "14px"}
            ),
            dcc.Graph(figure=fig_perf)
        ])

    # --- PAGE 4: Parity Plot for the Selected Model (Fold 1) ---
    elif active_tab == "tab-4":
        y_actual = pred_df["Real Values"]
        y_pred = pred_df[selected_model]
        min_val = min(y_actual.min(), y_pred.min())
        max_val = max(y_actual.max(), y_pred.max())

        fig_parity = go.Figure()
        # Scatter points
        fig_parity.add_trace(
            go.Scatter(
                x=y_actual,
                y=y_pred,
                mode="markers",
                name="Test Observations",
                marker=dict(color="#2ca02c", opacity=0.55, size=7),
                hovertemplate="Data ID: %{text}<br>Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
                text=pred_df.index
            )
        )
        # Red 45-degree ideal fit line
        fig_parity.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Ideal Fit (y = ŷ)",
                line=dict(color="red", dash="dash", width=2)
            )
        )
        fig_parity.update_layout(
            title=f"Parity Plot (Fold 1 Test Set) — {selected_model}",
            xaxis_title="Actual Life Expectancy (Years)",
            yaxis_title="Predicted Life Expectancy (Years)",
            height=550,
            template="plotly_white"
        )

        return html.Div([
            dcc.Graph(figure=fig_parity)
        ])


# ==============================================================================
# PART 4: RUN THE DASHBOARD
# ==============================================================================
# In VS Code / Colab: use jupyter_mode="external" to open a full-screen link (http://127.0.0.1:8050)
# OR change to jupyter_mode="inline" to display directly inside the notebook cell!
app.run(jupyter_mode="external", port=8050)


