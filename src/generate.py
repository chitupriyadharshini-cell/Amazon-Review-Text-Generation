import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load
model = load_model("model/final_model.h5")

with open("model/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 80

def generate_text(seed_text, next_words):
    for _ in range(next_words):
        seq = tokenizer.texts_to_sequences([seed_text])[0]
        seq = pad_sequences([seq], maxlen=max_len-1)

        predicted = model.predict(seq, verbose=0)[0]
        predicted_word = np.argmax(predicted)

        for word, index in tokenizer.word_index.items():
            if index == predicted_word:
                seed_text += " " + word
                break

    return seed_text

print(generate_text("this product is", 15))