import numpy as np

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.svm import SVR

from scipy.stats import pearsonr

from aeon.transformations.collection.convolution_based import MultiRocket



# ==========================================================
# LOAD TARGET
# ==========================================================

# Shape: (336,)
# Replace with your target variable
# y = np.load("fluid_intelligence.npy")

# ==========================================================
# LOAD GLASSER ACTIVATION FEATURES
# ==========================================================
#####Generating Regional based fMRI##########################
import os
import pickle
import numpy as np
from tqdm import tqdm

# ==========================================================
# PATHS
# ==========================================================

BASE_PATH = r"F:\fMRI_DATA\FMRI"

N_SUBJECTS = len(filtered_array)
N_ROIS = 360

START_TP = 400
END_TP = 800

# ==========================================================
# OUTPUT
# ==========================================================

X = np.zeros(
    (N_SUBJECTS, N_ROIS, END_TP - START_TP),
    dtype=np.float32
)

# ==========================================================
# LOAD DATA
# ==========================================================

for subj_idx, subj_id in enumerate(tqdm(filtered_array)):

    subj_folder = os.path.join(BASE_PATH, str(subj_id))

    for roi in range(1, N_ROIS + 1):

        file_path = os.path.join(
            subj_folder,
            f"class_{roi}.0.pkl"
        )

        with open(file_path, "rb") as f:
            data = pickle.load(f)

        data = np.asarray(data)

        # Expected shape:
        # (n_vertices, 1200)

        if data.shape[1] != 1200:
            raise ValueError(
                f"{file_path} has shape {data.shape}, "
                "expected (*,1200)"
            )

        # --------------------------------------------------
        # ROI mean time series
        # --------------------------------------------------

        roi_mean_ts = data.mean(axis=0)

        # --------------------------------------------------
        # Keep TP 400:800
        # --------------------------------------------------

        X[subj_idx, roi - 1, :] = roi_mean_ts[
            START_TP:END_TP
        ]

print("Final shape:", X.shape)

# Should print:
# (336, 360, 400)

np.save("Glasser360_ROI_400TP.npy", X)

print("Saved: Glasser360_ROI_400TP.npy")
Xg_rel1 = np.load("hcp_rel1_glasser360.npy")
Xg_rel2 = np.load("hcp_rel2_glasser360.npy")
Xg_wm9 = np.load("hcp_wm9_glasser360.npy")
Xg_lang3 = np.load("hcp_lang3_glasser360.npy")

X_glasser = np.concatenate(
    [
        Xg_rel1,
        Xg_rel2,
        Xg_wm9,
        Xg_lang3
    ],
    axis=1
)

print("Activation feature shape:", X_glasser.shape)

# Expected:
# (336, 1440)

# ==========================================================
# LOAD ROI TIME SERIES
# ==========================================================

roi_ts = np.load("Glasser360_ROI_400TP.npy")

print("ROI time-series shape:", roi_ts.shape)

# Expected:
# (336, 360, 400)

# ==========================================================
# CROSS VALIDATION
# ==========================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

all_preds = []
all_true = []

fold_corrs = []

# ==========================================================
# LOOP
# ==========================================================

for fold, (train_idx, test_idx) in enumerate(kf.split(X_glasser), 1):

    print("\n====================================")
    print(f"Fold {fold}")
    print("====================================")

    # ------------------------------------------------------
    # TARGET
    # ------------------------------------------------------

    y_train = y[train_idx]
    y_test = y[test_idx]

    # ------------------------------------------------------
    # ACTIVATION FEATURES
    # ------------------------------------------------------

    Xa_train = X_glasser[train_idx]
    Xa_test = X_glasser[test_idx]

    # ------------------------------------------------------
    # ROI TIME SERIES
    # ------------------------------------------------------

    roi_train = roi_ts[train_idx]
    roi_test = roi_ts[test_idx]

    # ------------------------------------------------------
    # MULTIROCKET
    # ------------------------------------------------------

    print("Fitting MultiRocket...")

    mr = MultiRocket(
        n_kernels=5000,
        random_state=42
    )

    Xmr_train = mr.fit_transform(roi_train)
    Xmr_test = mr.transform(roi_test)

    Xmr_train = np.asarray(Xmr_train)
    Xmr_test = np.asarray(Xmr_test)

    print("MultiRocket train:", Xmr_train.shape)
    print("MultiRocket test :", Xmr_test.shape)

    # ------------------------------------------------------
    # FUSION
    # ------------------------------------------------------

    X_train = np.concatenate(
        [
            0.9*Xa_train,
            0.1*Xmr_train
        ],
        axis=1
    )

    X_test = np.concatenate(
        [
            0.9*Xa_test,
            0.1*Xmr_test
        ],
        axis=1
    )

    print("Fusion train:", X_train.shape)
    print("Fusion test :", X_test.shape)

    # ------------------------------------------------------
    # SCALING
    # ------------------------------------------------------

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ------------------------------------------------------
    # RANDOM FOREST
    # ------------------------------------------------------

    rf = RandomForestRegressor(
        n_estimators=1500,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )

    # ------------------------------------------------------
    # ELASTIC NET
    # ------------------------------------------------------

    enet = ElasticNet(
        alpha=0.01,
        l1_ratio=0.5,
        max_iter=5000
    )

    # ------------------------------------------------------
    # SVR
    # ------------------------------------------------------

    svr = SVR(
        kernel="rbf",
        C=50,
        gamma=0.01
    )

    # ------------------------------------------------------
    # TRAIN
    # ------------------------------------------------------

    rf.fit(X_train, y_train)
    enet.fit(X_train, y_train)
    svr.fit(X_train, y_train)

    # ------------------------------------------------------
    # ENSEMBLE PREDICTION
    # ------------------------------------------------------

    pred_rf = rf.predict(X_test)
    pred_enet = enet.predict(X_test)
    pred_svr = svr.predict(X_test)

    pred = (
        0.4 * pred_rf +
        0.4 * pred_enet +
        0.2 * pred_svr
    )

    # ------------------------------------------------------
    # CORRELATION
    # ------------------------------------------------------

    corr = pearsonr(
        pred,
        y_test
    )[0]

    fold_corrs.append(corr)

    all_preds.extend(pred)
    all_true.extend(y_test)

    print(f"Fold Correlation = {corr:.4f}")

# ==========================================================
# FINAL RESULTS
# ==========================================================

overall_corr = pearsonr(
    all_preds,
    all_true
)[0]

print("\n====================================")
print("FINAL RESULTS")
print("====================================")

print(
    "Mean Fold Correlation:",
    np.mean(fold_corrs)
)

print(
    "Std Fold Correlation:",
    np.std(fold_corrs)
)

print(
    "Overall Correlation:",
    overall_corr
)

print("\nFold correlations:")
print(np.round(fold_corrs, 4))