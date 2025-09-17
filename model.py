import os
import tensorflow as tf
from pathlib import Path
from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.callbacks import TensorBoard
from config import actions, MODEL_PATH
from utils import load_data, split_data

log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)

def build_model():
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,1662)))
    model.add(LSTM(128, return_sequences=True, activation='relu'))
    model.add(LSTM(64, return_sequences=False, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(actions.shape[0], activation='softmax'))
    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

    return model

def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = build_model()
    model.fit(X_train, y_train, epochs=2000, callbacks=[tb_callback])

    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    return model