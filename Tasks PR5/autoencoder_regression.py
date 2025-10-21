"""
ПР5 - Автокодировщик и регрессионная модель
Вариант 1: X ∈ N(3,10), e ∈ N(0,0.3)
Цель регрессии: предсказать признак 1 (X^2+e) на основании остальных 6 признаков
"""

import numpy as np
import pandas as pd
from tensorflow.keras import layers, models, Model
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

def generate_data(n_samples=1000):
    np.random.seed(42)
    X = np.random.normal(3, 10, n_samples)
    e = np.random.normal(0, 0.3, n_samples)
    
    data = {
        'feature1': X**2 + e,
        'feature2': np.sin(X/2) + e,
        'feature3': np.cos(2*X) + e,
        'feature4': X - 3 + e,
        'feature5': -X + e,
        'feature6': np.abs(X) + e,
        'feature7': (X**3)/4 + e
    }
    
    return pd.DataFrame(data)

def create_autoencoder_regression(input_dim, encoding_dim):
    input_layer = layers.Input(shape=(input_dim,))
    
    encoder = layers.Dense(64, activation='relu')(input_layer)
    encoder = layers.Dense(32, activation='relu')(encoder)
    encoder = layers.Dense(encoding_dim, activation='relu')(encoder)
    
    decoder = layers.Dense(32, activation='relu')(encoder)
    decoder = layers.Dense(64, activation='relu')(decoder)
    decoder = layers.Dense(input_dim, activation='linear')(decoder)
    
    regression = layers.Dense(32, activation='relu')(encoder)
    regression = layers.Dense(16, activation='relu')(regression)
    regression = layers.Dense(1, activation='linear')(regression)
    
    autoencoder = Model(input_layer, decoder)
    regression_model = Model(input_layer, regression)
    
    full_model = Model(input_layer, [decoder, regression])
    
    return autoencoder, regression_model, full_model

data = generate_data()
print("Сгенерированные данные:")
print(data.head())

data.to_csv('tasks/PR5/generated_data.csv', index=False)
print("\nДанные сохранены в generated_data.csv")

X = data.values
y_target = X[:, 0]
X_features = X[:, 1:]

autoencoder, regression_model, full_model = create_autoencoder_regression(7, 3)

autoencoder.compile(optimizer=Adam(0.001), loss='mse')
regression_model.compile(optimizer=Adam(0.001), loss='mse')
full_model.compile(optimizer=Adam(0.001), loss=['mse', 'mse'])

print("\nОбучение автокодировщика...")
autoencoder.fit(X, X, epochs=100, batch_size=32, verbose=0)

print("Обучение регрессионной модели...")
regression_model.fit(X, y_target, epochs=100, batch_size=32, verbose=0)

print("Обучение полной модели...")
full_model.fit(X, [X, y_target], epochs=100, batch_size=32, verbose=0)

encoded_data = autoencoder.layers[3].output
decoder_input = layers.Input(shape=(3,))
decoder_layers = autoencoder.layers[4:]

encoding_model = Model(autoencoder.input, encoded_data)
decoding_model = Model(decoder_input, decoder_layers[0](decoder_input))
for layer in decoder_layers[1:]:
    decoding_model = Model(decoder_input, layer(decoding_model.output))

encoded = encoding_model.predict(X)
decoded = decoding_model.predict(encoded)
regression_pred = regression_model.predict(X)

print("\nРезультаты:")
print(f"Закодированные данные: {encoded.shape}")
print(f"Декодированные данные: {decoded.shape}")
print(f"Предсказания регрессии: {regression_pred.shape}")

pd.DataFrame(encoded).to_csv('tasks/PR5/encoded_data.csv', index=False)
pd.DataFrame(decoded).to_csv('tasks/PR5/decoded_data.csv', index=False)
pd.DataFrame(regression_pred).to_csv('tasks/PR5/regression_results.csv', index=False)

print("\nФайлы сохранены:")
print("- encoded_data.csv")
print("- decoded_data.csv") 
print("- regression_results.csv")

autoencoder.save('tasks/PR5/autoencoder_model.h5')
regression_model.save('tasks/PR5/regression_model.h5')
full_model.save('tasks/PR5/full_model.h5')

print("\nМодели сохранены:")
print("- autoencoder_model.h5")
print("- regression_model.h5")
print("- full_model.h5")
