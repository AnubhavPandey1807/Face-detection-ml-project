import os
import json
import numpy as np
import pickle

BASE = os.path.dirname(os.path.dirname(__file__))

DB_DIR = os.path.join(BASE, "database")
EMB_DIR = os.path.join(DB_DIR, "embeddings")
META_FILE = os.path.join(DB_DIR, "meta.json")
PKL_FILE = os.path.join(DB_DIR, "embeddings.pkl")

# Ensure directories exist
os.makedirs(EMB_DIR, exist_ok=True)

if not os.path.exists(META_FILE):
    with open(META_FILE, "w") as f:
        json.dump({}, f, indent=2)


# ------------------------------
#  Meta Helpers
# ------------------------------
def load_meta() -> dict:
    with open(META_FILE, "r") as f:
        return json.load(f)


def save_meta(meta: dict):
    with open(META_FILE, "w") as f:
        json.dump(meta, f, indent=2)


# ------------------------------
#  Save embedding
# ------------------------------
def save_embedding(name: str, emb: np.ndarray) -> str:
    """
    Saves embedding:
    - stores .npy file
    - updates meta.json
    - updates embeddings.pkl

    Returns filename.
    """

    meta = load_meta()

    idx = len(meta) + 1     # auto-ID
    fname = f"face_{idx}.npy"   # clean filename format

    # save npy
    path = os.path.join(EMB_DIR, fname)
    np.save(path, emb.astype("float32"))

    # store in meta.json
    meta[fname] = {
        "id": idx,
        "name": name,
        "file": fname
    }
    save_meta(meta)

    # also update pickle DB
    update_pickle_database()

    return fname


# ------------------------------
#  Build embeddings.pkl
# ------------------------------
def update_pickle_database():
    """
    Converts all NPY embeddings into one PKL database:
    {
       "embeddings": [...],
       "names": [...],
       "ids": [...]
    }
    """
    meta = load_meta()

    all_embs = []
    all_names = []
    all_ids = []

    for fname, info in meta.items():
        path = os.path.join(EMB_DIR, fname)

        if os.path.exists(path):
            emb = np.load(path)
            all_embs.append(emb)
            all_names.append(info["name"])
            all_ids.append(info["id"])

    data = {
        "embeddings": all_embs,
        "names": all_names,
        "ids": all_ids
    }

    with open(PKL_FILE, "wb") as f:
        pickle.dump(data, f)


# ------------------------------
#  Load embeddings
# ------------------------------
def load_all_embeddings():
    """
    Returns:
        embeddings: numpy array (N, 512)
        names: list[str]
        ids: list[int]
    """

    if not os.path.exists(PKL_FILE):
        return np.zeros((0, 512), dtype=np.float32), [], []

    try:
        with open(PKL_FILE, "rb") as f:
            data = pickle.load(f)

        embs = np.array(data["embeddings"], dtype=np.float32)
        names = data["names"]
        ids = data["ids"]

        if embs.ndim == 1:
            embs = np.zeros((0, 512), dtype=np.float32)

        return embs, names, ids

    except Exception as e:
        print("Error loading embeddings:", e)
        return np.zeros((0, 512), dtype=np.float32), [], []
