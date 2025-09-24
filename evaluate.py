import numpy as np
from sklearn.metrics import multilabel_confusion_matrix, accuracy_score
from utils import load_data, split_data
from model import load_or_train_model

X, y = load_data()
X_train, X_test, y_train, y_test = split_data(X, y)

model = load_or_train_model()

yhat = model.predict(X_test)
ytrue = np.argmax(y_test, axis=1).tolist()
yhat = np.argmax(yhat, axis=1).tolist()

multilabel_confusion_matrix(ytrue, yhat)
accuracy_score(ytrue, yhat)