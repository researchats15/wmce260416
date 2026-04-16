from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.datasets import make_regression
import numpy as np

# gen a synthetic regression dataset
X, y = make_regression(
    n_samples=100,
    n_features=2,
    n_informative=2,
    noise=10,
    random_state=123
)

# split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=123
)

#print("X_test: ", X_test)
#print("y_test: ", y_test)

# K=3
knn_regressor = KNeighborsRegressor(
    n_neighbors=3
)

# fit
knn_regressor.fit(
    X_train,
    y_train
)

# predict
predictions = knn_regressor.predict(X_test)

print("Predictions:", predictions)
