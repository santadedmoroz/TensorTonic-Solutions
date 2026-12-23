import math
from collections import Counter
import numpy as np

def bm25_score(query_tokens: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """
    Returns a NumPy array with one score per document.
    """
    if not docs:
        return np.array([], dtype=float)
    my_dict = {}
    idf_dict = {}
    counter = 0
    score=[]
    unique_terms = set(query_tokens)
    for terms in unique_terms:
        my_dict[terms] = 0
        idf_dict[terms] = 0
        for doc in docs:
            if terms in doc:
                my_dict[terms] += 1
        idf_dict[terms] = math.log((len(docs) - my_dict[terms] + 0.5) / (my_dict[terms] + 0.5) + 1)

    for doc in docs:
        counter += len(doc)
    avgdl = counter / len(docs)

    if avgdl == 0:
        return np.zeros(len(docs), dtype=float)
    
    for doc in docs:    
        counts = Counter(doc)
        doc_score = 0.0
        for terms in unique_terms:
            tf = counts[terms]
            if tf == 0:
                continue
            doc_score += (idf_dict[terms] * (tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avgdl))))
        score.append(doc_score)
    return np.array(score, dtype=float)
    

        
            


        
    

    


    


    pass