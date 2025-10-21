"""
ПР7 - Рекуррентная нейронная сеть для прогнозирования периодических сигналов
Вариант 1: Генерация и прогнозирование периодического сигнала
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler

def generate_sequence(length=1000):
    t = np.linspace(0, 4*np.pi, length)
    signal = np.sin(t) + 0.3*np.sin(3*t) + 0.1*np.random.randn(length)
    return signal

def gen_data_from_sequence(sequence, seq_length=50, prediction_steps=1):
    X, y = [], []
    for i in range(len(sequence) - seq_length - prediction_steps + 1):
        X.append(sequence[i:i+seq_length])
        y.append(sequence[i+seq_length:i+seq_length+prediction_steps])
    return np.array(X), np.array(y)

def create_rnn_model(input_shape, prediction_steps):
    model = models.Sequential([
        layers.LSTM(50, return_sequences=True, input_shape=input_shape),
        layers.Dropout(0.2),
        layers.LSTM(50, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(25),
        layers.Dense(prediction_steps)
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model

def draw_sequence(sequence, title="Sequence"):
    plt.figure(figsize=(12, 4))
    plt.plot(sequence)
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.grid(True)
    plt.show()

sequence = generate_sequence(1000)
print(f"Сгенерирована последовательность длиной {len(sequence)}")

draw_sequence(sequence[:200], "Первые 200 точек последовательности")

X, y = gen_data_from_sequence(sequence, seq_length=50, prediction_steps=1)
print(f"Подготовлен датасет: X={X.shape}, y={y.shape}")

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
y_scaled = scaler.transform(y.reshape(-1, y.shape[-1])).reshape(y.shape)

train_size = int(0.7 * len(X_scaled))
val_size = int(0.15 * len(X_scaled))

X_train = X_scaled[:train_size]
y_train = y_scaled[:train_size]
X_val = X_scaled[train_size:train_size+val_size]
y_val = y_scaled[train_size:train_size+val_size]
X_test = X_scaled[train_size+val_size:]
y_test = y_scaled[train_size+val_size:]

print(f"Разделение данных:")
print(f"Обучающая: {X_train.shape}")
print(f"Валидационная: {X_val.shape}")
print(f"Тестовая: {X_test.shape}")

model = create_rnn_model((X_train.shape[1], X_train.shape[2]), 1)
print("\nАрхитектура модели:")
model.summary()

history = model.fit(X_train, y_train,
                    epochs=50,
                    batch_size=32,
                    validation_data=(X_val, y_val),
                    verbose=1)

predictions = model.predict(X_test)
predictions_original = scaler.inverse_transform(predictions)
y_test_original = scaler.inverse_transform(y_test)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 3, 2)
test_indices = range(len(predictions_original))
plt.plot(test_indices, y_test_original, label='True Values', alpha=0.7)
plt.plot(test_indices, predictions_original, label='Predictions', alpha=0.7)
plt.title('Test Set Predictions')
plt.xlabel('Time Steps')
plt.ylabel('Value')
plt.legend()

plt.subplot(1, 3, 3)
plt.scatter(y_test_original, predictions_original, alpha=0.5)
plt.plot([y_test_original.min(), y_test_original.max()], 
         [y_test_original.min(), y_test_original.max()], 'r--', lw=2)
plt.title('True vs Predicted')
plt.xlabel('True Values')
plt.ylabel('Predicted Values')

plt.tight_layout()
plt.show()

mse = np.mean((predictions_original - y_test_original)**2)
print(f"\nСреднеквадратичная ошибка на тестовой выборке: {mse:.6f}")

model.save('tasks/PR7/rnn_model.h5')
print("Модель сохранена в rnn_model.h5")
