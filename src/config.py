import src.encoders as e
import src.utils as u

from functools import reduce
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, balanced_accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
MAIN_PARAMETERS = {
    "n_splits": 5,  # splits of cross-validation
    "timeout": 6000,  # maximum allowed run time in seconds
}
NUM_PROCESSES = 1  # pass to joblib.Parallel for parallel execution


ENCODERS = [
    e.DropEncoder(),
    e.OneHotEncoder(),
    e.BinaryEncoder(),
    e.OrdinalEncoder(),
    e.SumEncoder(),
    e.TargetEncoder(),
    e.WOEEncoder(),
    e.CVRegularized(e.TargetEncoder(), n_splits=5),
]
SELECTED_DATASETS = [
    "Australian",
    "credit-approval",
    "credit-g",
    "cylinder-bands",
    "dresses-sales",
    "heart-h",
    "ibm-employee-attrition",
    "mushroom",
    "profb",
    "sick",
    "students_scores",
    "thoracic-surgery",
    "tic-tac-toe",
    "vote",
]

DATASET_NAMES = {
    "no tuning": SELECTED_DATASETS,
    "model tuning": SELECTED_DATASETS,
    "full tuning": SELECTED_DATASETS,
}

DATASET_IDS = {}

for key, names in DATASET_NAMES.items():
    ids = []
    for name in names:
        dataset_id = u.DATASETS[name]
        ids.append(dataset_id)
    DATASET_IDS[key] = ids

MODELS = {
    "no tuning": [
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        KNeighborsClassifier(n_neighbors=5),
    ],
    "model tuning": [],
    "full tuning": [],
}

SCORINGS = [roc_auc_score, balanced_accuracy_score]

SCALERS = [RobustScaler()]
IMPUTERS_CAT = [e.DFImputer(SimpleImputer(strategy="most_frequent"))]
IMPUTERS_NUM = [e.DFImputer(SimpleImputer(strategy="median"))]
