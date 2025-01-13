import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import spacy
from spacy.lang.pl.stop_words import STOP_WORDS
import pl_core_news_lg
import string
import pandas as pd


def spacy_tokenizer(sentence):
    # Creating our token object, which is used to create documents with linguistic annotations.
    mytokens = parser(sentence)

    # Lemmatizing each token and converting each token into lowercase
    mytokens = [ word.lemma_.lower().strip() if word.lemma_ != "-PRON-" else word.lower_ for word in mytokens ]

    # Removing stop words
    mytokens = [ word for word in mytokens if word not in stop_words and word not in punctuations ]

    # return preprocessed list of tokens
    return mytokens


# LOAD SPACY AND DATA FOR TOKENIZATION
punctuations = string.punctuation

# Create our list of stopwords
nlp = spacy.load("pl_core_news_lg")
stop_words = spacy.lang.pl.stop_words.STOP_WORDS

# Load Polish tokenizer, tagger, parser, NER and word vectors
parser = pl_core_news_lg.load()


# DATA PREPRATION

df = pd.read_csv('ReklamaClean.csv',  sep='\t')
docs = df['Opis_czysty']
docs = [spacy_tokenizer(x) for x in docs]
docs_token = [" ".join(x) for x in docs]

# TFIDF VECTORS FOR DOCS
tfidf_vec = TfidfVectorizer()
tfidf_matrix = tfidf_vec.fit_transform(docs_token)

#USER QUERY
user_queries = ["Kosmetyki do włosów"]

# SEARCH FOR EACH ELEMENT IN QUERY
for user_query in user_queries:

    user_query_token = " ".join(spacy_tokenizer(user_query))
    query_vec = tfidf_vec.transform([user_query_token])

    cosine_similaries = cosine_similarity(query_vec, tfidf_matrix)
    top_id = cosine_similaries.argmax()
    #print(cosine_similaries.argmax())
    #print(docs[top_id])

    top_5_idx = np.argsort(cosine_similaries[0])[-5:]
    top_5_val = [cosine_similaries[0][i] for i in top_5_idx]

    # COSSIM VALUEUS
    #for x in top_5_val:
    #    print(x)

    # OUTPUT
    for x in top_5_idx[::-1]:
        print(df['Opis'][x])
        print(df['Link'][x])

