import numpy as np
import os

actions = np.array(['hello', 'thanks', 'iloveyou'])
colors = [(245,117,16), (117,245,16), (16,117,245)]
DATA_PATH = os.path.join('MP_DATA')
MODEL_PATH = os.path.join("model", "sign_language_detection_model.keras")
num_sequences = 30
sequence_length = 30
threshold = 0.5
