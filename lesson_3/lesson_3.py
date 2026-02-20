from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

train_path = Path(__file__).parent.parent / "train.csv"
data = pd.read_csv(train_path, nrows=50000)

# remove data with extreme outlier coordinates or negative fares
data = data.query('pickup_latitude > 40.7 and pickup_latitude < 40.8 and ' +
                  'dropoff_latitude > 40.7 and dropoff_latitude < 40.8 and ' +
                  'pickup_longitude > -74 and pickup_longitude < -73.9 and ' +
                  'dropoff_longitude > -74 and dropoff_longitude < -73.9 and ' +
                  'fare_amount > 0'
                  )

y = data.fare_amount

base_features = ['pickup_longitude',
                 'pickup_latitude',
                 'dropoff_longitude',
                 'dropoff_latitude']

X = data[base_features]


train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)
first_model = RandomForestRegressor(n_estimators=30, random_state=1).fit(train_X, train_y)
print("\n--- (1) Data sample: ---\n")
print(data.head())
print("\n--- (2) More information: ---\n")
print(data.describe())

# --- PARTIAL DEPENDENCE PLOT ---

from matplotlib import pyplot as plt
from sklearn.inspection import PartialDependenceDisplay
import os

feat_name = 'pickup_longitude'
display = PartialDependenceDisplay.from_estimator(first_model, val_X, [feat_name])

script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, '1_pickup_longitude.png')

plt.savefig(image_path, dpi=300, bbox_inches='tight')
print("\n--- (3) Graph saved as '1_pickup_longitude.png'! ---\n")
plt.show()

# for feat_name in base_features:
#     PartialDependenceDisplay.from_estimator(first_model, val_X, [feat_name])
#     plt.show()

# --- 2D PARTIAL DEPENDENCE PLOT ---

fig, ax = plt.subplots(figsize=(8, 6))
f_names = [('pickup_longitude', 'dropoff_longitude')]
PartialDependenceDisplay.from_estimator(first_model, val_X, f_names, ax=ax)

script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, '2_2d_partial_dependence.png')
plt.savefig(image_path, dpi=300, bbox_inches='tight')
print("\n--- (4) Graph saved as '2_2d_partial_dependence.png'! ---\n")
plt.show()

# --- ADDING ABSOLUTE DISTANCE VALUES ---

data['abs_lon_change'] = abs(data.dropoff_longitude - data.pickup_longitude)
data['abs_lat_change'] = abs(data.dropoff_latitude - data.pickup_latitude)

features_2  = ['pickup_longitude',
               'pickup_latitude',
               'dropoff_longitude',
               'dropoff_latitude',
               'abs_lat_change',
               'abs_lon_change']

X = data[features_2]
new_train_X, new_val_X, new_train_y, new_val_y = train_test_split(X, y, random_state=1)
second_model = RandomForestRegressor(n_estimators=30, random_state=1).fit(new_train_X, new_train_y)

feat_name = 'pickup_longitude'
disp = PartialDependenceDisplay.from_estimator(second_model, new_val_X, [feat_name])

script_folder = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_folder, '3_pickup_longitude.png')

plt.savefig(image_path, dpi=300, bbox_inches='tight')
print("\n--- (5) Graph saved as '3_pickup_longitude.png'! ---\n")
plt.show()