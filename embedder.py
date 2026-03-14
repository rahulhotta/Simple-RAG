from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

model = SentenceTransformer(EMBEDDING_MODEL)

def embed_text(chunks):
    embeddings = model.encode(chunks)
    print(model.get_sentence_embedding_dimension())
    embeddings = embeddings.tolist()
    return embeddings