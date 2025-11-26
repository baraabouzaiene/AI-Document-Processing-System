import os
from dotenv import load_dotenv

load_dotenv()
DATA_DIR = os.getenv("DATA_DIR", "./data")
DOC_DIR = os.path.join(DATA_DIR, "documents")
os.makedirs(DOC_DIR, exist_ok=True)
