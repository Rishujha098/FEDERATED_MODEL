import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from model_mobilenet_gru import build_mobilenet_gru

PATH = "DATASET/WISDM-Dataset-2021/data/WISDM_ar_v1.1_raw.txt"
cols = ["user","activity","timestamp","x","y","z"]

df = pd.read_csv(PATH, header=None, names=cols)
df.dropna(inplace=True)

label_map = {l:i for i,l in enumerate(df["activity"].unique())}
df["label"] = df["activity"].map(label_map)

scaler = StandardScaler()
df[["x","y","z"]] = scaler.fit_transform(df[["x","y","z"]])

WINDOW = 200
STEP = 100

def create_windows(df):
    X, y = [], []
    for user in df["user"].unique():
        user_df = df[df["user"] == user]
        for i in range(0, len(user_df)-WINDOW, STEP):
            X.append(user_df.iloc[i:i+WINDOW][["x","y","z"]].values)
            y.append(user_df.iloc[i:i+WINDOW]["label"].mode()[0])
    return np.array(X), np.array(y)

X, y = create_windows(df)
y = to_categorical(y)

model = build_mobilenet_gru((200, 3), y.shape[1])

model.compile(
    optimizer=Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X, y,
    epochs=40,
    batch_size=64,
    validation_split=0.2
)