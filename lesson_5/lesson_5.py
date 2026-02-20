import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import shap

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from pathlib import Path
import os
from matplotlib import pyplot as plt

path = Path(__file__).parent.parent / "train_new.csv"
data = pd.read_csv(path)

y = data.readmitted
base_features = ['number_inpatient', 'num_medications', 'number_diagnoses', 'num_lab_procedures', 
                 'num_procedures', 'time_in_hospital', 'number_outpatient', 'number_emergency', 
                 'gender_Female', 'payer_code_?', 'medical_specialty_?', 'diag_1_428', 'diag_1_414', 
                 'diabetesMed_Yes', 'A1Cresult_None']

# some versions of shap package error when mixing bools and numerics
X = data[base_features].astype(float)

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

# calculate shap values on smaller subset of the validation data for speed
small_val_X = val_X.iloc[:150]
my_model = RandomForestClassifier(n_estimators=30, random_state=1).fit(train_X, train_y)

print("\n--- (1) Data information: ---\n")
print(data.describe())

# --- SHAP VALUES ---

explainer = shap.TreeExplainer(my_model)
shap_values = explainer.shap_values(small_val_X)

shap.summary_plot(shap_values[:, :, 1], small_val_X, show=False)
script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, '1_shap_values.png')

plt.savefig(image_path, dpi=300, bbox_inches='tight')
print("\n--- (2) Graph saved as '1_shap_values.png'! ---\n")
plt.show()

# comparing 'diag_1_428' and 'payer_code_?'
feature_with_bigger_range_of_effects = 'diag_1_428'
bigger_effect_when_changed = 'diag_1_428'

# --- SHAP DEPENDENCE CONTRIBUTION ---

shap.dependence_plot('num_medications', shap_values[:, :, 1], small_val_X, show=False)
script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, '2_shap_dependence.png')

plt.savefig(image_path, dpi=300, bbox_inches='tight')
print("\n--- (3) Graph saved as '2_shap_dependence.png'! ---\n")
plt.show()

shap.dependence_plot('num_lab_procedures', shap_values[:, :, 1], small_val_X, show=False)
script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, '3_shap_dependence.png')

plt.savefig(image_path, dpi=300, bbox_inches='tight')
print("\n--- (4) Graph saved as '3_shap_dependence.png'! ---\n")
plt.show()