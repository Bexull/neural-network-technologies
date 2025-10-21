"""
ПР4 - Нейронная сеть для логических операций
Необходимо реализовать нейронную сеть вычисляющую результат заданной логической операции.
Вариант 1: (a and b) or (a and c)
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

def create_dataset():
    inputs = []
    outputs = []
    
    for a in [0, 1]:
        for b in [0, 1]:
            for c in [0, 1]:
                inputs.append([a, b, c])
                result = (a and b) or (a and c)
                outputs.append([result])
    
    return np.array(inputs, dtype=np.float32), np.array(outputs, dtype=np.float32)

def create_model():
    model = models.Sequential([
        layers.Dense(4, activation='relu', input_shape=(3,)),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model

def tensor_operations(inputs, weights):
    w1, b1, w2, b2 = weights
    
    hidden = tf.nn.relu(tf.matmul(inputs, w1) + b1)
    output = tf.nn.sigmoid(tf.matmul(hidden, w2) + b2)
    
    return output

def numpy_operations(inputs, weights):
    w1, b1, w2, b2 = weights
    
    hidden = np.maximum(0, np.dot(inputs, w1) + b1)
    output = 1 / (1 + np.exp(-(np.dot(hidden, w2) + b2)))
    
    return output

X, y = create_dataset()
print("Датасет:")
for i, (inp, out) in enumerate(zip(X, y)):
    a, b, c = inp
    print(f"a={int(a)}, b={int(b)}, c={int(c)} -> {int(out[0])}")

model = create_model()
print("\nМодель до обучения:")
print("Веса до обучения:")
weights_before = [layer.get_weights() for layer in model.layers]
for i, w in enumerate(weights_before):
    print(f"Слой {i+1}: W={w[0].shape}, b={w[1].shape}")

print("\nСравнение результатов до обучения:")
model_output = model.predict(X)
tensor_output = tensor_operations(X, [w[0] for w in weights_before])
numpy_output = numpy_operations(X, [w[0] for w in weights_before])

print("Модель:", model_output.flatten())
print("TensorFlow:", tensor_output.numpy().flatten())
print("NumPy:", numpy_output.flatten())

model.fit(X, y, epochs=1000, verbose=0)

print("\nМодель после обучения:")
weights_after = [layer.get_weights() for layer in model.layers]
for i, w in enumerate(weights_after):
    print(f"Слой {i+1}: W={w[0].shape}, b={w[1].shape}")

print("\nСравнение результатов после обучения:")
model_output = model.predict(X)
tensor_output = tensor_operations(X, [w[0] for w in weights_after])
numpy_output = numpy_operations(X, [w[0] for w in weights_after])

print("Модель:", model_output.flatten())
print("TensorFlow:", tensor_output.numpy().flatten())
print("NumPy:", numpy_output.flatten())

print("\nТочность модели:", model.evaluate(X, y, verbose=0)[1])
