import os
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
_model = SentenceTransformer(MODEL_NAME)

def embed_texts(texts):
    """
    Given a list of texts, return their embeddings as a NumPy array (float32).
    """
    vecs = _model.encode(texts, normalize_embeddings=True)
    return vecs.astype(np.float32)
