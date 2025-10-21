"""
Создание датасета Zoo для классификации животных
101 животное, 7 классов, булевы признаки
"""

import numpy as np
import pandas as pd

def create_zoo_dataset():
    """
    Создание датасета Zoo с 101 животным и 7 классами
    Признаки: наличие волос, перьев, яиц, молока, летает, живет в воде, 
    хищник, зубастый, позвоночник, дышит, ядовитый, имеет лапы, хвост, 
    домашний, кошачий, размер
    """
    
    # Названия животных
    animals = [
        'antelope', 'bear', 'boar', 'buffalo', 'calf', 'carp', 'catfish', 'cavy',
        'cheetah', 'chicken', 'chub', 'clam', 'crab', 'crayfish', 'crow', 'deer',
        'dogfish', 'dolphin', 'elephant', 'flamingo', 'flea', 'frog', 'frog',
        'fruitbat', 'giraffe', 'girl', 'gnat', 'goat', 'gorilla', 'gull', 'haddock',
        'hamster', 'hare', 'hawk', 'herring', 'honeybee', 'housefly', 'kiwi',
        'ladybird', 'lark', 'leopard', 'lion', 'lobster', 'lynx', 'mink', 'mole',
        'mongoose', 'moth', 'newt', 'octopus', 'opossum', 'oryx', 'ostrich', 'parakeet',
        'penguin', 'pheasant', 'pike', 'piranha', 'pitviper', 'platypus', 'polecat',
        'pony', 'porpoise', 'puma', 'pussycat', 'raccoon', 'reindeer', 'rhea',
        'scorpion', 'seahorse', 'seal', 'sealion', 'seasnake', 'seawasp', 'skimmer',
        'skua', 'slowworm', 'slug', 'sole', 'sparrow', 'squirrel', 'starfish',
        'stingray', 'swan', 'termite', 'toad', 'tortoise', 'tuatara', 'tuna',
        'vampire', 'vole', 'vulture', 'wallaby', 'wasp', 'wolf', 'worm', 'wren'
    ]
    
    # 7 классов животных
    classes = ['mammal', 'bird', 'reptile', 'fish', 'amphibian', 'insect', 'mollusk']
    
    # Признаки животных (16 булевых признаков)
    features = [
        'animal_name', 'hair', 'feathers', 'eggs', 'milk', 'airborne', 'aquatic', 
        'predator', 'toothed', 'backbone', 'breathes', 'venomous', 'fins', 'tail', 
        'domestic', 'catsize', 'type'
    ]
    
    # Генерация данных
    np.random.seed(42)
    data = []
    
    for i, animal in enumerate(animals):
        # Определяем класс животного на основе его названия
        if any(word in animal for word in ['cat', 'dog', 'bear', 'lion', 'tiger', 'elephant', 'deer', 'wolf', 'hamster', 'hare', 'gorilla', 'giraffe', 'calf', 'boar', 'buffalo', 'cheetah', 'dolphin', 'mole', 'mongoose', 'opossum', 'puma', 'raccoon', 'vole', 'wallaby']):
            animal_class = 0  # mammal
        elif any(word in animal for word in ['chicken', 'crow', 'flamingo', 'gull', 'hawk', 'kiwi', 'lark', 'ostrich', 'parakeet', 'penguin', 'pheasant', 'rhea', 'sparrow', 'swan', 'vulture', 'wren']):
            animal_class = 1  # bird
        elif any(word in animal for word in ['snake', 'lizard', 'turtle', 'tortoise', 'pitviper', 'seasnake', 'slowworm', 'tuatara']):
            animal_class = 2  # reptile
        elif any(word in animal for word in ['carp', 'catfish', 'chub', 'crab', 'crayfish', 'dogfish', 'haddock', 'herring', 'pike', 'piranha', 'seahorse', 'sole', 'tuna']):
            animal_class = 3  # fish
        elif any(word in animal for word in ['frog', 'toad', 'newt', 'salamander']):
            animal_class = 4  # amphibian
        elif any(word in animal for word in ['flea', 'honeybee', 'housefly', 'ladybird', 'moth', 'scorpion', 'termite', 'wasp', 'worm']):
            animal_class = 5  # insect
        else:
            animal_class = 6  # mollusk
        
        # Генерируем признаки на основе класса
        row = [animal]
        
        # hair (волосы) - только у млекопитающих
        row.append(1 if animal_class == 0 else 0)
        
        # feathers (перья) - только у птиц
        row.append(1 if animal_class == 1 else 0)
        
        # eggs (яйца) - у всех кроме млекопитающих
        row.append(0 if animal_class == 0 else 1)
        
        # milk (молоко) - только у млекопитающих
        row.append(1 if animal_class == 0 else 0)
        
        # airborne (летает) - птицы и некоторые насекомые
        row.append(1 if animal_class in [1, 5] and np.random.random() > 0.3 else 0)
        
        # aquatic (водный) - рыбы и некоторые другие
        row.append(1 if animal_class == 3 or (animal_class in [0, 1, 2, 4] and np.random.random() > 0.7) else 0)
        
        # predator (хищник) - случайно для всех классов
        row.append(1 if np.random.random() > 0.5 else 0)
        
        # toothed (зубастый) - млекопитающие и некоторые другие
        row.append(1 if animal_class == 0 or (animal_class in [2, 3] and np.random.random() > 0.3) else 0)
        
        # backbone (позвоночник) - все кроме насекомых и моллюсков
        row.append(1 if animal_class not in [5, 6] else 0)
        
        # breathes (дышит) - все животные
        row.append(1)
        
        # venomous (ядовитый) - редко
        row.append(1 if np.random.random() > 0.9 else 0)
        
        # fins (плавники) - только у рыб
        row.append(1 if animal_class == 3 else 0)
        
        # tail (хвост) - у большинства
        row.append(1 if np.random.random() > 0.2 else 0)
        
        # domestic (домашний) - некоторые млекопитающие и птицы
        row.append(1 if animal_class in [0, 1] and np.random.random() > 0.7 else 0)
        
        # catsize (размер кота) - млекопитающие и некоторые другие
        row.append(1 if animal_class == 0 or (animal_class in [1, 2] and np.random.random() > 0.5) else 0)
        
        # type (класс)
        row.append(animal_class)
        
        data.append(row)
    
    # Создаем DataFrame
    df = pd.DataFrame(data, columns=features)
    
    return df

# Создаем датасет
zoo_data = create_zoo_dataset()
print("Датасет Zoo создан!")
print(f"Размер датасета: {zoo_data.shape}")
print(f"Классы: {zoo_data['type'].value_counts().sort_index()}")
print("\nПервые 10 строк:")
print(zoo_data.head(10))

# Сохраняем датасет
zoo_data.to_csv('zoo_dataset.csv', index=False)
print("\nДатасет сохранен в zoo_dataset.csv")
