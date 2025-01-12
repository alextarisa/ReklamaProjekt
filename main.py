import spacy

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.base import TransformerMixin
from sklearn.pipeline import Pipeline

import string
from spacy.lang.pl.stop_words import STOP_WORDS
from spacy.lang.pl import Polish

from sklearn.model_selection import train_test_split

punctuations = string.punctuation

# Create our list of stopwords
nlp = spacy.load("pl_core_news_sm")
stop_words = spacy.lang.pl.stop_words.STOP_WORDS


print(punctuations)
# Load English tokenizer, tagger, parser, NER and word vectors
parser = Polish()

sentence = "Jedziesz do domu na święta? 🎄 Nie zapomnij o sprawdzeniu połączeń i zakupie biletów kolejowych z @jakdojade_official 🚆"

doc = parser(sentence)

print(*doc, sep="\n")
for token in doc:
    print(token.lemma_)



# Creating our tokenizer function
def spacy_tokenizer(sentence):
    # Creating our token object, which is used to create documents with linguistic annotations.
    mytokens = parser(sentence)
    print(mytokens)
    # Lemmatizing each token and converting each token into lowercase
    mytokens = [ word.lower_ for word in mytokens ]

    # Removing stop words
    mytokens = [ word for word in mytokens if word not in stop_words and word not in punctuations ]

    # return preprocessed list of tokens
    return mytokens

sentence = "Jedziesz do domu na święta? 🎄 Nie zapomnij o sprawdzeniu połączeń i zakupie biletów kolejowych z @jakdojade_official 🚆"

tokens = spacy_tokenizer(sentence)
print(tokens)

class predictors(TransformerMixin):
    def transform(self, X, **transform_params):
        # Cleaning Text
        return [clean_text(text) for text in X]

    def fit(self, X, y=None, **fit_params):
        return self

    def get_params(self, deep=True):
        return {}

def clean_text(text):
    # Removing spaces and converting text into lowercase
    return text.strip().lower()

bow_vector = CountVectorizer(tokenizer = spacy_tokenizer, ngram_range=(1,1))
tfidf_vector = TfidfVectorizer(tokenizer = spacy_tokenizer)
