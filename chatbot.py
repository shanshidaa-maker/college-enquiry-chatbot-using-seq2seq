import json
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load dataset
with open("dataset.json", "r") as file:
    data = json.load(file)

patterns = []
responses = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern.lower())
        responses.append(intent["responses"][0].lower())

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(patterns + responses)

X = tokenizer.texts_to_sequences(patterns)
Y = tokenizer.texts_to_sequences(responses)

max_len = max(max(len(x) for x in X),
              max(len(y) for y in Y))

X = pad_sequences(X, maxlen=max_len, padding="post")
Y = pad_sequences(Y, maxlen=max_len, padding="post")

vocab_size = len(tokenizer.word_index) + 1

# LSTM Model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, 64),
    tf.keras.layers.LSTM(128, return_sequences=True),
    tf.keras.layers.Dense(vocab_size, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

Y = np.expand_dims(Y, -1)

# Training
model.fit(X, Y, epochs=200, verbose=1)

model.save("chatbot_model.keras")

print("COLLEGE ENQUIRY CHATBOT")
print("Type 'exit' to stop the chatbot.")

# Chatbot
while True:
    user_input = input("You: ").lower()

    if user_input == "exit":
        print("Chatbot: Thank you!")
        break

    sequence = tokenizer.texts_to_sequences([user_input])
    sequence = pad_sequences(
        sequence, maxlen=max_len, padding="post"
    )

    prediction = model.predict(sequence, verbose=0)

    predicted_words = np.argmax(prediction[0], axis=1)

    index_word = {
        value: key
        for key, value in tokenizer.word_index.items()
    }

    answer = [
        index_word.get(word_id, "")
        for word_id in predicted_words
        if word_id != 0
    ]

    print("Chatbot:", " ".join(answer))