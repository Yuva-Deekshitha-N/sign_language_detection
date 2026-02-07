# train_model.py

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam


DATA_PATH = os.path.join('MP_Data')
actions = np.array(['hello', 'thanks', 'iloveyou'])
no_sequences = 30
sequence_length = 30
label_map = {label: num for num, label in enumerate(actions)}

# Load Data
sequences, labels = [], []

for action in actions:
    for sequence in range(no_sequences):
        try:
            window = []
            for frame_num in range(sequence_length):
                file_path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy")
                res = np.load(file_path)
                window.append(res)
            sequences.append(window)
            labels.append(label_map[action])
        except FileNotFoundError:
            print(f"Skipping incomplete: {action}/{sequence}")
            continue

X = np.array(sequences)

# Normalize
X = X / np.max(X)

y = to_categorical(labels).astype(int)

print("X shape:", X.shape)  # Should be (samples, 30, 258)
print("y shape:", y.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


# Model Architecture
model = Sequential()

model.add(LSTM(128, return_sequences=True, activation='tanh', input_shape=(30, 1662)))
model.add(Dropout(0.3))

model.add(LSTM(128, return_sequences=True, activation='tanh'))
model.add(Dropout(0.3))

model.add(LSTM(64, return_sequences=False, activation='tanh'))
model.add(Dropout(0.3))

model.add(Dense(128, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))


# Compile Model
optimizer = Adam(learning_rate=0.0005)

model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)


# Callbacks
log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

lr_scheduler = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=10,
    verbose=1
)

# Train
model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=400,
    callbacks=[tb_callback, early_stop, lr_scheduler]
)

# Save Model
model.save('action.h5')
print("Model saved as 'action.h5'")

# Evaluation
res = model.predict(X_test)
y_pred = np.argmax(res, axis=1)
y_true = np.argmax(y_test, axis=1)

print("\nModel Accuracy: {:.2f}%".format(accuracy_score(y_true, y_pred) * 100))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Plot Confusion Matrix
plt.figure(figsize=(6, 6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()

tick_marks = np.arange(len(actions))
plt.xticks(tick_marks, actions, rotation=45)
plt.yticks(tick_marks, actions)

thresh = cm.max() / 2.
for i in range(len(cm)):
    for j in range(len(cm[i])):
        plt.text(j, i, format(cm[i][j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i][j] > thresh else "black")

plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.show()

# Classification Report
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=actions))
