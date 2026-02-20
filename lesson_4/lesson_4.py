from pathlib import Path
import pandas as pd

path = Path(__file__).parent.parent / "train_new.csv"
data = pd.read_csv(path)

print("\n--- (1) Data columns: ---\n")
print(data.columns)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

y = data.readmitted

base_features = [c for c in data.columns if c != "readmitted"]

X = data[base_features]

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)
my_model = RandomForestClassifier(n_estimators=30, random_state=1).fit(train_X, train_y)

# --- PERMUTATION IMPORTANCE ---

import eli5
from eli5.sklearn import PermutationImportance

perm = PermutationImportance(my_model, random_state=1).fit(val_X, val_y)
weights_df = eli5.explain_weights_df(perm, feature_names = val_X.columns.tolist())

print("\n--- (2) Permutation Importance results: ---\n")
print(weights_df)

# --- PARTIAL DEPENDENCE ---

import os
from matplotlib import pyplot as plt
from sklearn.inspection import PartialDependenceDisplay

feat_name = 'number_inpatient'
display = PartialDependenceDisplay.from_estimator(my_model, val_X, [feat_name])

script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, '1_partial_dependence.png')

plt.savefig(image_path, dpi=300, bbox_inches='tight')
print("\n--- (3) Grafh saved as '1_partial_dependence.png'! ---\n")
plt.show()

feat_name = 'time_in_hospital'
display = PartialDependenceDisplay.from_estimator(my_model, val_X, [feat_name])

script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, '2_partial_dependence.png')

plt.savefig(image_path, dpi=300, bbox_inches='tight')
print("\n--- (4) Grafh saved as '2_partial_dependence.png'! ---\n")
plt.show()

# simple pandas groupby showing the average readmission rate for each time_in_hospital
# concat to keep validation data separate, rather than using all original data
all_train = pd.concat([train_X, train_y], axis=1)
all_train.groupby(['time_in_hospital']).mean().readmitted.plot()

script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, '3_all_train.png')

plt.savefig(image_path, dpi=300, bbox_inches='tight')
print("\n--- (5) Grafh saved as '3_all_train.png'! ---\n")
plt.show()

# --- SHAP VALUES ---

# SHAP values to show the effect of each feature of a given patient
import shap  # package used to calculate Shap values

sample_data_for_prediction = val_X.iloc[0].astype(float)  # to test function

def patient_risk_factors(model, patient_data):
    # create object that can calculate shap values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(patient_data)
    shap.initjs()
    return shap.force_plot(explainer.expected_value[1], shap_values[1], patient_data)
