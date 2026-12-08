# %%
#--------Task 2: Classification----------------------- 
## (Preprocessing & Scaling from Assignment 1)
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

## Adjust the path if the Excel file is in the same directory instead of ../Datasets/
df = pd.read_excel('../Datasets/10_Student_Performance.xlsx', sheet_name='student-por.csv')

## Create binary target 'Class' (Pass if G3 >= 10, Fail if G3 < 10)
df['Class'] = np.where(df['G3'] >= 10, 'Pass', 'Fail')
Y_raw = df['Class']
X = df.drop(['Class', 'G3'], axis=1)

## Feature engineering from Assignment 1 (drop G1, G2 to avoid multicollinearity)
X['G_Avg'] = (X['G1'] + X['G2']) / 2
X['Grade_Change'] = X['G2'] - X['G1']
X = X.drop(['G1', 'G2'], axis=1)

## Encode target Y (Fail = 0, Pass = 1) as a Series to preserve original dataset indices
le = LabelEncoder()
Y = pd.Series(le.fit_transform(Y_raw), index=df.index, name='Class')

## One-hot encode categorical features (produces 41 numeric features)
X = pd.get_dummies(X, drop_first=True, dtype=int)

## Check missing values (Assignment 1 confirmed 0 NaN values)
print("Total NaN values:", X.isnull().sum().sum())

## Split the data to train (80%) and test (20%) with the exact same seed as Assignment 1
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

## Fit MinMaxScaler ONLY on the training set to prevent data leakage
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("X shape:", X.shape, "| Y shape:", Y.shape)
print("X_train shape:", X_train.shape, "| X_test shape:", X_test.shape)


# %%
##---Question 1-----
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import xgboost as xgb
import catboost as cb
import lightgbm as lgb

## Construct the 4 base classification models
models = {
    "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
    "XGBoost": xgb.XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss', verbosity=0),
    "CatBoost": cb.CatBoostClassifier(random_seed=42, verbose=0),
    "LightGBM": lgb.LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)
}

print("Constructed Classification Models:", list(models.keys()))

# %%
### Question 2 (Part 1): Hyperparameter Tuning with GridSearchCV

## Define the hyperparameter grid to test for each classification model
param_grids = {
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", None]
    },
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0]
    },
    "CatBoost": {
        "iterations": [300, 500],
        "depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1]
    },
    "LightGBM": {
        "n_estimators": [100, 200],
        "max_depth": [-1, 5, 10],
        "num_leaves": [15, 31],
        "learning_rate": [0.05, 0.1]
    }
}

## Run GridSearchCV for each model from Question 1 and save the best parameters
best_params = {}

for name, model in models.items():
    print(f"Tuning {name}...")
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        cv=5,
        scoring="accuracy"
    )
    grid_search.fit(X_train_scaled, Y_train)

    # Save the winning dictionary of parameters
    best_params[name] = grid_search.best_params_

    print(f"=== {name} ===")
    print("Best Parameters:", grid_search.best_params_)
    print(f"Best GridSearch CV Accuracy: {grid_search.best_score_:.4f}\n")

# %%
### Question 2 (Part 2): 5-Fold Cross-Validation Evaluation
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score

## Create the 5 disjoint folds (exact same split settings as Assignment 1)
kf = KFold(n_splits=5, random_state=42, shuffle=True)

## Create storage dictionaries for Train and Test accuracy across the 5 folds
model_names = list(models.keys())
metrics_a2 = {
    name: {"acc_train": [], "acc_test": []}
    for name in model_names
}

## Placeholder to save Fold 1 test predictions (we will need this in Question 3 & 5)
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

    # Create fresh models using the winning hyperparameters from Part 1 (** unpacks the dict!)
    tuned_models_fold = {
        "Random Forest": RandomForestClassifier(**best_params["Random Forest"], random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(**best_params["XGBoost"], random_state=42, n_jobs=-1, eval_metric='logloss', verbosity=0),
        "CatBoost": cb.CatBoostClassifier(**best_params["CatBoost"], random_seed=42, verbose=0),
        "LightGBM": lgb.LGBMClassifier(**best_params["LightGBM"], random_state=42, n_jobs=-1, verbose=-1)
    }

    # On Fold 1, start the prediction table with the real test labels
    if fold_num == 1:
        fold1_preds = pd.DataFrame({"Real Values": Y_te}, index=Y_te.index)

    # Train and evaluate all 4 tuned models on the current fold
    for name, model in tuned_models_fold.items():
        model.fit(X_tr_sc, Y_tr)
        pred_tr = model.predict(X_tr_sc).ravel()
        pred_te = model.predict(X_te_sc).ravel()

        # Save Train and Test accuracy for this fold
        metrics_a2[name]["acc_train"].append(accuracy_score(Y_tr, pred_tr))
        metrics_a2[name]["acc_test"].append(accuracy_score(Y_te, pred_te))

        # Save Fold 1 test predictions for Question 3 and Question 5
        if fold_num == 1:
            fold1_preds[name] = pred_te

## Display the fold-by-fold Test Accuracy table and average accuracy
df_acc_folds = pd.DataFrame(
    {name: metrics_a2[name]["acc_test"] for name in model_names},
    index=[f"Fold {i}" for i in range(1, 6)]
)
print("--- 5-Fold Cross-Validation Test Accuracy (Each Fold) ---")
display(df_acc_folds.round(4))

print("\n--- Average Test Accuracy Across 5 Folds ---")
print(df_acc_folds.mean().sort_values(ascending=False).round(4))

# %% [markdown]
# - **5-Fold Cross-Validation Ranking (Average Test Accuracy):** **CatBoost** performs best overall with an average test accuracy of **`0.9337`**, followed by **XGBoost (`0.9230`)**, **LightGBM (`0.9214`)**, and **Random Forest (`0.9168`)**.
# - **Fold-by-Fold Behavior:** CatBoost reaches the highest individual fold score (`0.9538` on Fold 4) despite a lower score on Fold 1 (`0.9000`). XGBoost (`0.9077`–`0.9385`) and LightGBM (`0.9077`–`0.9380`) stay closely grouped across all 5 folds, while Random Forest shows the widest fold range (`0.8846` on Fold 2 to `0.9462` on Fold 4).

# %%
### Question 3: Prediction Results DataFrame (Fold 1 Test Set) 

## Create a clean copy of our saved Fold 1 predictions from Question 2 (Part 2)
pred_df = fold1_preds.copy()

## Verify the dimensions and column names (should be 130 rows x 5 columns)
print("Predictions DataFrame shape:", pred_df.shape)
print("Columns:", list(pred_df.columns))

## Output the first 15 rows of real vs. predicted labels (0 = Fail, 1 = Pass)
display(pred_df.head(15))

## Compare predicted class counts vs. actual class counts on Fold 1
class_counts = pred_df.apply(lambda col: col.value_counts()).rename(index={0: "Fail (0)", 1: "Pass (1)"})
print("\n--- Class Distribution on Fold 1 Test Set ---")
display(class_counts)

## Count how many students each model misclassified on Fold 1
fold1_errors = pd.Series({
    col: (pred_df[col] != pred_df["Real Values"]).sum()
    for col in pred_df.columns[1:]
})
print("\n--- Misclassified Observations on Fold 1 (out of 130) ---")
print(fold1_errors)

# %% [markdown]
# - **High agreement on the displayed sample:** Across the first 15 test observations shown from Fold 1 (all `Pass (1)`), all 4 models unanimously predict `1`, matching the real values with zero errors in that slice.
# - **Close class balance:** On the 130 Fold 1 test observations (`115` Pass / `15` Fail), XGBoost, CatBoost, and LightGBM closely mirror the true distribution (`114` Pass / `16` Fail each), while Random Forest predicts slightly more failures (`111` Pass / `19` Fail).
# - **Fold 1 error comparison:** **XGBoost** and **LightGBM** perform best on Fold 1 with **11 misclassifications** each (`0.9154` accuracy), followed by **Random Forest** with **12 errors** (`0.9077`), and **CatBoost** with **13 errors** (`0.9000`)—showing why a single fold's ranking can differ from the overall 5-fold CV winner (CatBoost).

# %%
###Question 4: Accuracy DataFrame Comparing All 8 Models (Assignments 1 & 2) 
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

## Prepare storage for the 4 Assignment 1 models (same structure as metrics_a2)
a1_names = ["Logistic Regression", "Decision Tree", "SVM", "KNN"]
metrics_a1 = {
    name: {"acc_train": [], "acc_test": []}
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

    # Optimal Assignment 1 models (exact tuned parameters from Assignment 1)
    a1_models_fold = {
        "Logistic Regression": LogisticRegression(C=100, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=3, min_samples_split=2, random_state=42),
        "SVM": SVC(C=100, kernel="linear"),
        "KNN": KNeighborsClassifier(n_neighbors=11, weights="distance")
    }

    for name, model in a1_models_fold.items():
        model.fit(X_tr_sc, Y_tr)
        pred_tr = model.predict(X_tr_sc)
        pred_te = model.predict(X_te_sc)

        metrics_a1[name]["acc_train"].append(accuracy_score(Y_tr, pred_tr))
        metrics_a1[name]["acc_test"].append(accuracy_score(Y_te, pred_te))

## Merge Assignment 1 and Assignment 2 dictionaries into one dictionary of all 8 models
all_metrics = {**metrics_a1, **metrics_a2}

## Build the Accuracy DataFrame (Rows = 8 models, Columns = Training & Test mean across 5 folds)
df_acc = pd.DataFrame(
    {name: [np.mean(d["acc_train"]), np.mean(d["acc_test"])] for name, d in all_metrics.items()},
    index=["Training", "Test"]
).T

## Output the DataFrame sorted from BEST to WORST on the Test set
print("--- Classification Accuracy (5-Fold CV Mean, Higher is Better) ---")
display(df_acc.sort_values(by="Test", ascending=False).round(4))

# %% [markdown]
# - **Best Performing Models (Test Accuracy):** The three gradient boosting models take the top three spots—**CatBoost (`0.9337`)** ranks 1st, followed by **XGBoost (`0.9230`)** and **LightGBM (`0.9214`)**.
# - **Assignment 2 vs. Assignment 1:** Three of the four new ensemble models outperform all Assignment 1 models, while **Logistic Regression (`0.9199`)** remains the strongest Assignment 1 model and finishes 4th overall—slightly ahead of **Random Forest (`0.9168`)**, **Decision Tree (`0.9122`)**, and **SVM (`0.9106`)**.
# - **Training vs. Test Fit:** All four Assignment 2 ensembles reach `1.0000` training accuracy on this 649-row dataset yet still achieve strong test accuracy (`0.9168`–`0.9337`). **Decision Tree** (`0.9414` train / `0.9122` test) and **Logistic Regression** (`0.9569` train / `0.9199` test) show the smallest train–test gaps, whereas **KNN** (`1.0000` train / `0.8444` test) exhibits the heaviest overfitting and ranks last by a wide margin.

# %%
### Question 5: Confusion Matrices for the 4 New Models (Plotly) 
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix

## List of the 4 newly created ensemble models and readable class labels
new_models = ["Random Forest", "XGBoost", "CatBoost", "LightGBM"]
class_labels = ["Fail (0)", "Pass (1)"]

## Create a 2x2 grid of subplots (same layout style as Task 1 Question 5)
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[f"Confusion Matrix: {name}" for name in new_models],
    horizontal_spacing=0.15,
    vertical_spacing=0.18
)

## Grid coordinates (row, col) for each of the 4 plots
positions = [(1, 1), (1, 2), (2, 1), (2, 2)]

## Loop through each model, compute its confusion matrix, and plot it as a heatmap
for (r, c), name in zip(positions, new_models):
    y_actual = pred_df["Real Values"]
    y_pred = pred_df[name]

    # Compute the 2x2 confusion matrix: rows = Actual [0, 1], cols = Predicted [0, 1]
    cm = confusion_matrix(y_actual, y_pred, labels=[0, 1])

    # Add the heatmap with the exact student counts printed inside each cell
    fig.add_trace(
        go.Heatmap(
            z=cm,
            x=class_labels,
            y=class_labels,
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=16),
            colorscale="Blues",
            showscale=False,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Students: %{z}<extra></extra>"
        ),
        row=r, col=c
    )

    # Label axes and reverse the Y-axis so Fail (0) appears on top (standard layout)
    fig.update_xaxes(title_text="Predicted Label", row=r, col=c)
    fig.update_yaxes(title_text="Actual Label", autorange="reversed", row=r, col=c)

## Style the overall figure layout and display it
fig.update_layout(
    title_text="Confusion Matrices for Newly Created Ensemble Models (Fold 1 Test Set)",
    height=750,
    width=900,
    template="plotly_white"
)

fig.show()

# %% [markdown]
# - **Strong detection of both classes:** On the Fold 1 test set (`15` Fail / `115` Pass), all 4 ensemble models successfully identify the majority of failing students rather than simply predicting the majority `Pass` class.
# - **Best overall balance on Fold 1:** **XGBoost** and **LightGBM** achieve identical confusion matrices (`TN = 10`, `FP = 5`, `FN = 6`, `TP = 109`), tying for the fewest total errors (`11` misclassifications out of `130`).
# - **Best failing-student detection on Fold 1:** **Random Forest** catches the most failing students (`TN = 11`, only `4` missed failures), at the cost of slightly more false alarms on passing students (`FN = 8`, `TP = 107`, `12` total errors).
# - **CatBoost on Fold 1:** CatBoost produces `13` errors on Fold 1 (`TN = 9`, `FP = 6`, `FN = 7`, `TP = 108`), which is its lowest single-fold split despite ranking 1st on average across all 5 folds.

# %% [markdown]
# ### Question 6: Best-Performing Model Conclusion (Assignments 1 & 2)
# 
# - **Overall Winner:** Across all 8 models evaluated with 5-Fold Cross-Validation on the test set, **CatBoost** is the best-performing model with a mean test accuracy of **`0.9337`**.
# - **Top Tier (Gradient Boosting Ensembles):** All three gradient boosting models from Assignment 2 take the top 3 ranks—**CatBoost (`0.9337`)**, **XGBoost (`0.9230`)**, and **LightGBM (`0.9214`)**—with CatBoost ahead of XGBoost by `0.0107` and ahead of the best Assignment 1 model (**Logistic Regression**, `0.9199`) by `0.0138`.
# - **Middle Tier (Linear, Single Tree & Bagging):** **Logistic Regression (`0.9199`)** from Assignment 1 finishes 4th overall, narrowly outperforming **Random Forest (`0.9168`)**, **Decision Tree (`0.9122`)**, and **SVM (`0.9106`)**. These four models perform very similarly on unseen test data, though Decision Tree (`0.9414` train) and Logistic Regression (`0.9569` train) have smaller train–test gaps than Random Forest (`1.0000` train).
# - **Lowest Performer:** **KNN (`0.8444` test accuracy / `1.0000` train accuracy)** ranks last by a wide margin—trailing CatBoost by `0.0893`—because distance-based classification struggles in the 41-feature space with class imbalance.

# %%
###Question 7: Top 3 Best Models by Test Accuracy (Plotly Bar Plot) 
import plotly.express as px

## Sort all 8 models from highest to lowest Test Accuracy and take the Top 3
top_3_df = df_acc["Test"].sort_values(ascending=False).head(3).reset_index()
top_3_df.columns = ["Model", "Test Accuracy"]

## Print the winning 3 models and display their summary table
top_3_models = top_3_df["Model"].tolist()
print("Top 3 Best Models:", top_3_models)
display(top_3_df.round(4))

## Build the Plotly Bar Plot
fig_top3 = px.bar(
    top_3_df,
    x="Model",
    y="Test Accuracy",
    color="Model",
    text_auto=".4f",
    title="Top 3 Best Classification Models (5-Fold CV Test Accuracy)",
    template="plotly_white"
)

## Place the exact accuracy numbers neatly above each bar
fig_top3.update_traces(textposition="outside")

## Zoom the Y-axis so the small differences between the top 3 bars are clearly visible
y_min = top_3_df["Test Accuracy"].min() - 0.01
y_max = min(1.0, top_3_df["Test Accuracy"].max() + 0.005)

fig_top3.update_layout(
    yaxis_range=[y_min, y_max],
    xaxis_title="Selected Models",
    yaxis_title="Mean Test Accuracy (5-Fold CV)",
    showlegend=False,
    height=500,
    width=750
)

fig_top3.show()

# %% [markdown]
# - **Selected Top 3 Models:** Based on 5-Fold Cross-Validation test accuracy across all 8 models, the top 3 classification models are **CatBoost (`0.9337`)**, **XGBoost (`0.9230`)**, and **LightGBM (`0.9214`)**.
# - **Visual Takeaway:** All three top performers are gradient boosting ensembles, with **CatBoost** holding a clear lead (`+0.0107` over XGBoost and `+0.0123` over LightGBM), while XGBoost and LightGBM perform very closely to each other.


