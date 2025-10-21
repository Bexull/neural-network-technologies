"""
ПР6 - Сверточная нейронная сеть для классификации геометрических фигур
Вариант 1: Классификация изображений с прямоугольником или кругом
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def generate_rectangle_circle_data(n_samples=1000, img_size=32):
    images = []
    labels = []
    
    for i in range(n_samples):
        img = np.zeros((img_size, img_size))
        
        if i % 2 == 0:
            x1, y1 = np.random.randint(5, img_size-15, 2)
            x2, y2 = x1 + np.random.randint(8, 15), y1 + np.random.randint(8, 15)
            img[y1:y2, x1:x2] = 1
            labels.append(0)
        else:
            center_x, center_y = np.random.randint(8, img_size-8, 2)
            radius = np.random.randint(4, 8)
            y, x = np.ogrid[:img_size, :img_size]
            mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
            img[mask] = 1
            labels.append(1)
        
        images.append(img)
    
    return np.array(images), np.array(labels)

def create_cnn_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

X, y = generate_rectangle_circle_data(1000, 32)
print(f"Сгенерировано {len(X)} изображений размером {X.shape[1]}x{X.shape[2]}")
print(f"Классы: {np.unique(y)}")

X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
y_categorical = to_categorical(y, 2)

X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

print(f"Обучающая выборка: {X_train.shape}")
print(f"Тестовая выборка: {X_test.shape}")

model = create_cnn_model((32, 32, 1), 2)
print("\nАрхитектура модели:")
model.summary()

history = model.fit(X_train, y_train,
                    epochs=20,
                    batch_size=32,
                    validation_data=(X_test, y_test),
                    verbose=1)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nТочность на тестовой выборке: {test_acc:.4f}")

predictions = model.predict(X_test)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = np.argmax(y_test, axis=1)

print(f"\nПримеры предсказаний:")
for i in range(10):
    print(f"Изображение {i}: Истинный класс = {true_classes[i]}, Предсказанный = {predicted_classes[i]}")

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

model.save('tasks/PR6/cnn_model.h5')
print("\nМодель сохранена в cnn_model.h5")
