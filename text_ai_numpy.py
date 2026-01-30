import numpy as np
import re

# ======================
# 1. Данные
# ======================
texts = [
    "мне очень понравилось",
    "это было ужасно",
    "просто отлично",
    "я недоволен",
    "супер",
    "плохой опыт",
    "очень хорошо",
    "совсем не понравилось"
]

labels = np.array([1, 0, 1, 0, 1, 0, 1, 0])

# ======================
# 2. Токенизация
# ======================
def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()

vocab = {}
def build_vocab(texts):
    idx = 0
    for text in texts:
        for word in tokenize(text):
            if word not in vocab:
                vocab[word] = idx
                idx += 1

build_vocab(texts)

# ======================
# 3. Векторизация
# ======================
def vectorize(text):
    vec = np.zeros(len(vocab))
    for word in tokenize(text):
        if word in vocab:
            vec[vocab[word]] += 1
    return vec

X = np.array([vectorize(t) for t in texts])
y = labels.reshape(-1, 1)

# ======================
# 4. Нейросеть (1 слой)
# ======================
weights = np.random.rand(X.shape[1], 1)
bias = np.zeros((1,))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

lr = 0.1
epochs = 1000

# ======================
# 5. Обучение
# ======================
for epoch in range(epochs):
    z = X @ weights + bias
    preds = sigmoid(z)

    error = preds - y
    weights -= lr * X.T @ error / len(X)
    bias -= lr * np.mean(error)

# ======================
# 6. Предсказание
# ======================
def predict(text):
    vec = vectorize(text)
    z = vec @ weights + bias
    prob = sigmoid(z)[0]
    return "Позитив 😊" if prob > 0.5 else "Негатив 😡"

# ======================
# 7. Тест
# ======================
while True:
    text = input("\nВведи текст (или exit): ")
    if text.lower() == "exit":
        break
    print(predict(text))
