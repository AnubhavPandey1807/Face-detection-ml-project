import numpy as np
from typing import Tuple, List, Optional


def l2_normalize(x: np.ndarray, eps=1e-10) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (norm + eps)


def match_embedding(
    emb: np.ndarray,
    db_embs: np.ndarray,
    db_names: List[str],
    threshold: float = 0.8
) -> Tuple[Optional[str], float, Optional[int]]:
    
    # ❌ No registered faces
    if db_embs is None or db_embs.size == 0:
        return None, 0.0, None

    # Ensure db_embs is always 2D (N, 512)
    if db_embs.ndim == 1:
        db_embs = db_embs.reshape(1, -1)

    # Normalize
    emb_n = l2_normalize(emb.reshape(1, -1))        # (1,512)
    db_n = l2_normalize(db_embs)                    # (N,512)

    # Cosine similarity
    sims = (db_n @ emb_n.T).squeeze()               # (N,)

    # If only 1 value, ensure it's still indexable
    sims = np.array(sims).reshape(-1)

    best_idx = int(np.argmax(sims))
    best_score = float(sims[best_idx])
    best_name = db_names[best_idx]

    # Apply threshold
    if best_score >= threshold:
        return best_name, best_score, best_idx

    return None, best_score, best_idx
