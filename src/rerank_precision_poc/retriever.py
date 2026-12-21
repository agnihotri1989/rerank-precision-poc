import re
from rerank_precision_poc.schemas import Document, RankedDoc

def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))

# query = python ai course
def fast_stage1_retrieve(query: str, docs: list[Document], top_k: int = 5) -> list[RankedDoc]:
    """
    Stage-1 Fast Retriever (Surface word overlap).
    Speed bahut fast hai, par gehri meaning (jaise 'cancel' vs 'bounce') samajh nahi pata.
    """
    # ye user ki query ko clean set mein convert karke return krta hain
    # q_words = {'python', 'ai', 'course'} 
    q_words = _words(query)
    scored: list[tuple[Document, float]] = []

    for doc in docs:
        # yahan document ke words ka set banata hain
        d_words = _words(doc.text)

        overlap = len(q_words & d_words) / max(len(q_words), 1)
        scored.append((doc, round(overlap, 4)))
    # yahan scored mein list of tuples hai. to item[1] yahan per 2 element of tuple hain 
    scored.sort(key=lambda item: item[1], reverse=True)

    return [
        RankedDoc(doc_id=doc.doc_id, text=doc.text, score=score, rank=idx)
        for idx, (doc, score) in enumerate(scored[:top_k], start=1)
    ]


