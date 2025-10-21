"""
Анализ датасета Zoo и создание простой нейронной сети для классификации
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Загружаем датасет
zoo_data = pd.read_csv('zoo_dataset.csv')
print("=== АНАЛИЗ ДАТАСЕТА ZOO ===")
print(f"Размер датасета: {zoo_data.shape}")
print(f"Количество животных: {len(zoo_data)}")
print(f"Количество признаков: {zoo_data.shape[1] - 2}")  # исключаем animal_name и type

# Анализ классов
print("\n=== РАСПРЕДЕЛЕНИЕ КЛАССОВ ===")
class_names = ['mammal', 'bird', 'reptile', 'fish', 'amphibian', 'insect', 'mollusk']
class_counts = zoo_data['type'].value_counts().sort_index()
for i, count in enumerate(class_counts):
    print(f"Класс {i} ({class_names[i]}): {count} животных")

# Статистический анализ признаков
print("\n=== СТАТИСТИЧЕСКИЙ АНАЛИЗ ПРИЗНАКОВ ===")
feature_columns = [col for col in zoo_data.columns if col not in ['animal_name', 'type']]
print("Признаки:", feature_columns)

# Анализ корреляций
print("\n=== КОРРЕЛЯЦИИ ПРИЗНАКОВ С КЛАССОМ ===")
for feature in feature_columns:
    correlation = zoo_data[feature].corr(zoo_data['type'])
    print(f"{feature}: {correlation:.3f}")

# Подготовка данных для обучения
X = zoo_data[feature_columns].values
y = zoo_data['type'].values

print(f"\n=== ПОДГОТОВКА ДАННЫХ ===")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"Уникальные классы: {np.unique(y)}")

# Простая нормализация данных
X_normalized = (X - X.mean()) / X.std()

# Разделение на обучающую и тестовую выборки
def train_test_split_simple(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    n_samples = len(X)
    n_test = int(n_samples * test_size)
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]

X_train, X_test, y_train, y_test = train_test_split_simple(X_normalized, y, test_size=0.2)

print(f"\n=== РАЗДЕЛЕНИЕ ДАННЫХ ===")
print(f"Обучающая выборка: {X_train.shape}")
print(f"Тестовая выборка: {X_test.shape}")
print(f"Распределение классов в обучающей выборке: {np.bincount(y_train)}")
print(f"Распределение классов в тестовой выборке: {np.bincount(y_test)}")

# Простая нейронная сеть с одним скрытым слоем
class SimpleNeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.learning_rate = learning_rate
        
        # Инициализация весов
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.softmax(self.z2)
        return self.a2
    
    def backward(self, X, y, output):
        m = X.shape[0]
        
        # One-hot encoding для y
        y_onehot = np.zeros((m, 7))
        y_onehot[np.arange(m), y] = 1
        
        # Ошибка на выходном слое
        dz2 = output - y_onehot
        dW2 = (1/m) * np.dot(self.a1.T, dz2)
        db2 = (1/m) * np.sum(dz2, axis=0, keepdims=True)
        
        # Ошибка на скрытом слое
        dz1 = np.dot(dz2, self.W2.T) * self.sigmoid_derivative(self.a1)
        dW1 = (1/m) * np.dot(X.T, dz1)
        db1 = (1/m) * np.sum(dz1, axis=0, keepdims=True)
        
        # Обновление весов
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
    
    def train(self, X, y, epochs=1000):
        losses = []
        accuracies = []
        
        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)
            
            # Вычисление потерь
            y_onehot = np.zeros((len(y), 7))
            y_onehot[np.arange(len(y)), y] = 1
            loss = -np.mean(np.sum(y_onehot * np.log(output + 1e-8), axis=1))
            losses.append(loss)
            
            # Вычисление точности
            predictions = np.argmax(output, axis=1)
            accuracy = np.mean(predictions == y)
            accuracies.append(accuracy)
            
            # Backward pass
            self.backward(X, y, output)
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
        
        return losses, accuracies
    
    def predict(self, X):
        output = self.forward(X)
        return np.argmax(output, axis=1)

# Создание и обучение модели
print("\n=== СОЗДАНИЕ НЕЙРОННОЙ СЕТИ ===")
nn = SimpleNeuralNetwork(input_size=X_train.shape[1], hidden_size=32, output_size=7, learning_rate=0.01)

print("Архитектура сети:")
print(f"Входной слой: {X_train.shape[1]} нейронов")
print(f"Скрытый слой: 32 нейрона")
print(f"Выходной слой: 7 нейронов")

print("\n=== ОБУЧЕНИЕ МОДЕЛИ ===")
losses, accuracies = nn.train(X_train, y_train, epochs=1000)

# Предсказания на тестовой выборке
predictions = nn.predict(X_test)
test_accuracy = np.mean(predictions == y_test)

print(f"\n=== РЕЗУЛЬТАТЫ ===")
print(f"Точность на тестовой выборке: {test_accuracy:.4f}")

# Матрица ошибок
def confusion_matrix_simple(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for i in range(len(y_true)):
        cm[y_true[i], y_pred[i]] += 1
    return cm

cm = confusion_matrix_simple(y_test, predictions, 7)

print("\n=== МАТРИЦА ОШИБОК ===")
print("Истинные\\Предсказанные", end="")
for i in range(7):
    print(f"\t{i}", end="")
print()

for i in range(7):
    print(f"Класс {i} ({class_names[i]})", end="")
    for j in range(7):
        print(f"\t{cm[i,j]}", end="")
    print()

# Визуализация результатов
plt.figure(figsize=(15, 5))

# График обучения
plt.subplot(1, 3, 1)
plt.plot(losses)
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.subplot(1, 3, 2)
plt.plot(accuracies)
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

# Матрица ошибок
plt.subplot(1, 3, 3)
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=45)
plt.yticks(tick_marks, class_names)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

plt.tight_layout()
plt.show()

print("\n=== АНАЛИЗ РЕЗУЛЬТАТОВ ===")
print("Модель успешно обучена!")
print(f"Финальная точность: {test_accuracy:.4f}")
print("Матрица ошибок показывает качество классификации по каждому классу.")
