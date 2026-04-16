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
# list_of_tuples_for_charting_feature1 = [ (sample[1], label) for sample, label in zip(ds_samples, ds_labels) ]
# list_of_tuples_for_charting_feature2 = [ (sample[2], label) for sample, label in zip(ds_samples, ds_labels) ]
# list_of_tuples_for_charting_feature3 = [ (sample[3], label) for sample, label in zip(ds_samples, ds_labels) ]

feature_values_for_charting_feature0 = [ pair[0] for pair in list_of_tuples_for_charting_feature0 ]
label_values_for_charting_feature0 = [ pair[1] for pair in list_of_tuples_for_charting_feature0 ]

plt.scatter(
    label_values_for_charting_feature0, # x-values
    feature_values_for_charting_feature0, # y-values
    c=label_values_for_charting_feature0 # c for color (color by x, in this case)
)
x_legend = f"Type of Iris"
y_legend = f"{ds_features_names[0]}"
title = f"{ds_features_names[0]} measures, by type of Iris"

# remove unnecessary x points (those without ys)
plt.xticks(
    range(len(ds_labels_names)), # 3 discrete points
    ds_labels_names # 3 labels
)

plt.xlabel(x_legend)
plt.ylabel(y_legend)
plt.title(title)

plt.show()
