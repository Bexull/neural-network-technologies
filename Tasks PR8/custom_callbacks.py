"""
ПР8 - Собственные CallBack'ы для обучения нейронных сетей
Вариант 1: Сохранение трех наилучших моделей
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.utils import to_categorical
from datetime import datetime
import os

class BestModelsCallback(callbacks.Callback):
    def __init__(self, prefix="model", save_dir="tasks/PR8/saved_models"):
        super().__init__()
        self.prefix = prefix
        self.save_dir = save_dir
        self.best_models = []
        self.best_scores = []
        self.max_models = 3
        
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
    
    def on_epoch_end(self, epoch, logs=None):
        current_score = logs.get('val_accuracy', 0)
        
        if len(self.best_models) < self.max_models:
            self.best_models.append(epoch)
            self.best_scores.append(current_score)
            self._save_model(epoch, current_score)
        else:
            worst_idx = np.argmin(self.best_scores)
            if current_score > self.best_scores[worst_idx]:
                old_epoch = self.best_models[worst_idx]
                self.best_models[worst_idx] = epoch
                self.best_scores[worst_idx] = current_score
                self._save_model(epoch, current_score)
                self._remove_old_model(old_epoch)
    
    def _save_model(self, epoch, score):
        current_date = datetime.now().strftime("%Y%m%d")
        filename = f"{current_date}_{self.prefix}_{epoch}.h5"
        filepath = os.path.join(self.save_dir, filename)
        self.model.save(filepath)
        print(f"Сохранена модель: {filename} (точность: {score:.4f})")
    
    def _remove_old_model(self, epoch):
        for file in os.listdir(self.save_dir):
            if f"_{epoch}.h5" in file:
                os.remove(os.path.join(self.save_dir, file))
                print(f"Удалена старая модель: {file}")

def generate_simple_data(n_samples=1000):
    X = np.random.rand(n_samples, 28, 28, 1)
    y = np.random.randint(0, 2, n_samples)
    y_categorical = to_categorical(y, 2)
    return X, y_categorical

def create_simple_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(2, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

X, y = generate_simple_data(1000)
X_train, X_test, y_train, y_test = np.split(X, [800]), np.split(y, [800])

model = create_simple_cnn()
print("Архитектура модели:")
model.summary()

best_models_callback = BestModelsCallback(prefix="best_model")

history = model.fit(X_train, y_train,
                    epochs=20,
                    batch_size=32,
                    validation_data=(X_test, y_test),
                    callbacks=[best_models_callback],
                    verbose=1)

print(f"\nЛучшие модели сохранены:")
for i, (epoch, score) in enumerate(zip(best_models_callback.best_models, best_models_callback.best_scores)):
    print(f"Модель {i+1}: Эпоха {epoch}, Точность {score:.4f}")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.show()

print("\nСохраненные файлы в папке saved_models:")
for file in os.listdir("tasks/PR8/saved_models"):
    print(f"- {file}")
