import spacy
from spacy.lang.pl.stop_words import STOP_WORDS
import pl_core_news_lg
import string

IN = 'przyklad.txt'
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

