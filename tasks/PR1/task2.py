"""
Задача №2
Написать функцию на вход, которой подается строка. 
Функция должна вернуть true, если каждый символ в строке встречается только 1 раз, 
иначе должна вернуть false.
"""

def unique_chars(s):
    return len(set(s)) == len(s)

print(unique_chars("abc"))
print(unique_chars("hello"))
print(unique_chars(""))
print(unique_chars("a"))
