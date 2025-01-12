from transformers import BertModel, BertTokenizer
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
import torch
from sklearn.metrics.pairwise import cosine_similarity


IN = 'przyklad.txt'

model = SentenceTransformer('distiluse-base-multilingual-cased-v2')

def get_data(IN):
    with open(IN, encoding="utf-8") as file:
        data_in = [line.strip() for line in file.readlines()]

    return data_in


docs = get_data(IN)




query = "Kosmetyki do włosów"



query_embedding = model.encode(query)
corpus_embeddings = model.encode(docs)
similarities = cos_sim(query_embedding, corpus_embeddings)
print(similarities)
#Sort by decreasing score
#doc_score_pairs = sorted(similarities, key=lambda x: x[1], reverse=True)

most_sim_doc_id = similarities.argmax()

most_sim_doc = docs[most_sim_doc_id]
print(most_sim_doc)