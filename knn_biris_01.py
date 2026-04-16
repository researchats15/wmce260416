# pip install scikit-learn
# knn_biris_01.py
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import numpy as np

ds_iris = load_iris()

ds_samples = ds_iris.data

ds_labels = ds_iris.target
ds_labels_names = ds_iris.target_names
ds_features_names = ds_iris.feature_names

list_samples = ds_samples.tolist()

list_labels = ds_labels.tolist()

for sample, label in zip(list_samples, list_labels):
    print(f"sample: {sample}, label: {label} ({ds_labels_names[label]})")
# for

list_of_tuples_for_charting_feature0 = [ (sample[0], label) for sample, label in zip(ds_samples, ds_labels) ]
feature_values_for_charting_feature0 = [ pair[0] for pair in list_of_tuples_for_charting_feature0 ]
label_values_for_charting_feature0 = [ pair[1] for pair in list_of_tuples_for_charting_feature0 ]


plt.scatter(
    label_values_for_charting_feature0,
    feature_values_for_charting_feature0,

)
y_legend = f"{ds_features_names[0]}"
x_legend = f"Type of Iris"

# remove unnecessary x points (those without ys)
plt.xticks(
    range(len(ds_labels_names)), # 3 discrete points
    ds_labels_names # 3 labels
)

plt.ylabel(y_legend)
plt.xlabel("Type of Iris")
plt.title(f"{ds_features_names[0]} measures, by type of Iris")
plt.show()
