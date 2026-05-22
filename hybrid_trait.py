import numpy as np
from scipy.stats import pearsonr

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.svm import SVR
from sktime.transformations.panel.rocket import MultiRocket

#########Loading y--traits####################################
## filtered_array load subjects data
# For Reading Ability: ReadEng_Unadj
# For Fluid Intelligence: CogFluidComp_AgeAdj
# For Processing Speed: PMAT24_A_CR
# For Openness to Experience: NEOFAC_O
# For Extraversion: NEOFAC_E
import pandas as pd

# load the file
df = pd.read_excel(r"C:\Users\ADMIN\Downloads\hcpp.xlsx")

# convert Subject to string so it matches filtered_array
df["Subject"] = df["Subject"].astype(str)

# set Subject as index
df = df.set_index("Subject")

# extract ReadEng_Unadj for your subjects
y = df.loc[filtered_array, "CogFluidComp_AgeAdj"].values

print("Shape:", y.shape)
print("First 10:", y[:10])

# ============================================================
# LOAD SPATIAL ACTIVATION MAP FEATURES
# ============================================================

X_rel1  = np.load(r"C:\Users\ADMIN\hcp_rel1_trait.npy")
X_rel2  = np.load(r"C:\Users\ADMIN\hcp_rel2_trait.npy")
X_wm9   = np.load(r"C:\Users\ADMIN\hcp_wm9_trait.npy")
X_lang3 = np.load(r"C:\Users\ADMIN\hcp_lang3_trait.npy")

# ============================================================
# LOAD TEMPORAL fMRI DATA FOR MULTIROCKET
# Shape expected: (subjects, channels/parcels, timepoints)
# ============================================================

X1 = np.load(r"C:\Users\ADMIN\hcp_200_iq.npy") #Load your HCP data
# ============================================================
# LOAD TARGET VARIABLE
# ============================================================

# Replace with your actual target file
# Example:
# y = np.load(r"C:\Users\ADMIN\iq_scores.npy")

# ============================================================
# SPATIAL FEATURE CONCATENATION
# ============================================================

X_spatial = np.concatenate(
    [X_rel1, X_rel2, X_wm9, X_lang3],
    axis=1
)

print("Spatial feature shape:", X_spatial.shape)
print("Temporal data shape:", X1.shape)
print("Target shape:", y.shape)

# ============================================================
# PCA DIMENSIONS TO TEST
# ============================================================

pca_dims = [250]
# ============================================================
# CROSS VALIDATION
# ============================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

preds = []
actual = []
fold_corrs = []

# ============================================================
# FOLD LOOP
# ============================================================

for fold, (train_idx, test_idx) in enumerate(kf.split(X_spatial)):

    print(f"\n========== Fold {fold+1} ==========")

    # ====================================================
    # SPLIT
    # ====================================================

    X_spatial_train = X_spatial[train_idx]
    X_spatial_test  = X_spatial[test_idx]

    X_temp_train = X1[train_idx]
    X_temp_test  = X1[test_idx]

    y_train = y[train_idx]
    y_test  = y[test_idx]

    # ====================================================
    # MULTIROCKET FEATURE EXTRACTION
    # ====================================================

    multirocket = MultiRocket(
        num_kernels=10000 #Can be changed based on the computatuion
    )

    X_temp_train_mr = multirocket.fit_transform(
        X_temp_train
    )

    X_temp_test_mr = multirocket.transform(
        X_temp_test
    )

    # dataframe -> numpy
    X_temp_train_mr = X_temp_train_mr.to_numpy()
    X_temp_test_mr = X_temp_test_mr.to_numpy()

    print(
        "MultiRocket feature shape:",
        X_temp_train_mr.shape
    )

    # ====================================================
    # STANDARDIZATION
    # ====================================================

    spatial_scaler = StandardScaler()
    temp_scaler = StandardScaler()

    X_spatial_train_scaled = (
        spatial_scaler.fit_transform(
            X_spatial_train
        )
    )

    X_spatial_test_scaled = (
        spatial_scaler.transform(
            X_spatial_test
        )
    )

    X_temp_train_scaled = (
        temp_scaler.fit_transform(
            X_temp_train_mr
        )
    )

    X_temp_test_scaled = (
        temp_scaler.transform(
            X_temp_test_mr
        )
    )

    # ====================================================
    # HYBRID FEATURE CONCATENATION
    # ====================================================

    spatial_weight = 0.75
    temporal_weight = 0.25

    X_train_combined = np.concatenate(
        [
            spatial_weight * X_spatial_train_scaled,
            temporal_weight * X_temp_train_scaled
        ],
        axis=1
    )

    X_test_combined = np.concatenate(
        [
            spatial_weight * X_spatial_test_scaled,
            temporal_weight * X_temp_test_scaled
        ],
        axis=1
    )

    print(
    "Combined feature shape:",
    X_train_combined.shape
    )

    # ====================================================
    # PCA AFTER CONCATENATION
    # ====================================================

    pca = PCA(
        n_components=250,
        random_state=42
    )

    X_train_combined = pca.fit_transform(
        X_train_combined
        )

    X_test_combined = pca.transform(
        X_test_combined
    )

    print(
        "PCA feature shape:",
        X_train_combined.shape
    )

    # ====================================================
    # MODELS
    # ====================================================

    rf = RandomForestRegressor(
        n_estimators=1500,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42
    )

    enet = ElasticNet(
        alpha=0.01,
        l1_ratio=0.5,
        max_iter=5000
    )

    svr = SVR(
        kernel='rbf',
        C=50,
        gamma=0.01
    )

    # ====================================================
    # TRAIN
    # ====================================================

    rf.fit(X_train_combined, y_train)
    enet.fit(X_train_combined, y_train)
    svr.fit(X_train_combined, y_train)

    # ====================================================
    # PREDICTIONS
    # ====================================================

    rf_pred = rf.predict(X_test_combined)
    enet_pred = enet.predict(X_test_combined)
    svr_pred = svr.predict(X_test_combined)

    # ====================================================
    # HYBRID ENSEMBLE
    # ====================================================

    y_pred = (
        0.4 * rf_pred +
        0.4 * enet_pred +
        0.2 * svr_pred
    )

    # ====================================================
    # CORRELATION
    # ====================================================

    fold_corr = pearsonr(
        y_pred,
        y_test
    )[0]

    print(
        f"Fold Correlation: "
        f"{fold_corr:.4f}"
    )

    fold_corrs.append(
        fold_corr
    )

    preds.extend(y_pred)
    actual.extend(y_test)

# ============================================================
# FINAL RESULT
# ============================================================

final_corr = pearsonr(
    preds,
    actual
)[0]

print("\n================================")
print("FINAL HYBRID RESULT")
print("================================")

print(
    f"Final Correlation: "
    f"{final_corr:.4f}"
)

print(
    f"Mean Fold Correlation: "
    f"{np.mean(fold_corrs):.4f}"
)
