import numpy as np
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.base import TransformerMixin
from sklearn.metrics.pairwise import cosine_similarity

import spacy
from spacy.lang.pl.stop_words import STOP_WORDS
import pl_core_news_lg
import string

IN = 'data.tsv'
punctuations = string.punctuation

# Create our list of stopwords
nlp = spacy.load("pl_core_news_lg")
stop_words = spacy.lang.pl.stop_words.STOP_WORDS


# Load English tokenizer, tagger, parser, NER and word vectors
parser = pl_core_news_lg.load()


def get_data(IN):
    with open(IN, encoding="utf-8") as file:
        data_in = [line.strip() for line in file.readlines()]

    return data_in

def spacy_tokenizer(sentence):
    # Creating our token object, which is used to create documents with linguistic annotations.
    mytokens = parser(sentence)
    # Lemmatizing each token and converting each token into lowercase
    mytokens = [ word.lemma_.lower().strip() if word.lemma_ != "-PRON-" else word.lower_ for word in mytokens ]

    # Removing stop words
    mytokens = [ word for word in mytokens if word not in stop_words and word not in punctuations ]

    # return preprocessed list of tokens
    return mytokens


docs = get_data(IN)
tfidf_vec = TfidfVectorizer()

tfidf_matrix = tfidf_vec.fit_transform(docs)

user_queries = ["Szampon"]
for user_query in user_queries:

    query_vec = tfidf_vec.transform([user_query])

    cosine_similaries = cosine_similarity(query_vec, tfidf_matrix)
    # print(cosine_similaries)
    top_id = cosine_similaries.argmax()
    print(cosine_similaries.argmax())
    print(docs[top_id])
    top_5_idx =  np.argsort(cosine_similaries[0])[-5:]
    top_5_val = [cosine_similaries[0][i] for i in top_5_idx]
    for x in top_5_val:
        print(x)
    for x in top_5_idx[::-1]:
        print(x)
        print(docs[x])


    #cos_list = cosine_similaries.tolist()[0]
    ## print(cos_list)

    #top = [cos_list.index(value) for value in sorted(cos_list, key=lambda  x:float(x), reverse = True)]

    #most_sim_doc_ids = top[:10]
    #for id in most_sim_doc_ids:
    #    most_sim_doc = docs[id]
    #    print(most_sim_doc)
#