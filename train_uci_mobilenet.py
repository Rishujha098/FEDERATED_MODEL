import numpy as np
import os
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report
from model_mobilenet_gru import build_mobilenet_gru

BASE = "DATASET/UCI-HAR Dataset"
TRAIN_SIG = os.path.join(BASE, "train", "Inertial Signals")
TEST_SIG  = os.path.join(BASE, "test", "Inertial Signals")

def load_signals(path, files):
    data = []
    for f in files:
        data.append(np.loadtxt(os.path.join(path, f)))
    return np.stack(data, axis=-1)

TRAIN_FILES = [
    "body_acc_x_train.txt","body_acc_y_train.txt","body_acc_z_train.txt",
    "body_gyro_x_train.txt","body_gyro_y_train.txt","body_gyro_z_train.txt",
    "total_acc_x_train.txt","total_acc_y_train.txt","total_acc_z_train.txt"
]

TEST_FILES = [f.replace("train","test") for f in TRAIN_FILES]

X_train = load_signals(TRAIN_SIG, TRAIN_FILES)
X_test  = load_signals(TEST_SIG, TEST_FILES)

y_train = np.loadtxt(os.path.join(BASE,"train/y_train.txt")) - 1
y_test  = np.loadtxt(os.path.join(BASE,"test/y_test.txt")) - 1

y_train = to_categorical(y_train, 6)
y_test  = to_categorical(y_test, 6)

def standardize(X):
    mean = X.mean(axis=(0,1), keepdims=True)
    std = X.std(axis=(0,1), keepdims=True) + 1e-8
    return (X - mean) / std

X_train = standardize(X_train)
X_test  = standardize(X_test)

model = build_mobilenet_gru((128, 9), 6)

model.compile(
    optimizer=Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.2
)

pred = model.predict(X_test).argmax(axis=1)
true = y_test.argmax(axis=1)

print(classification_report(true, pred))