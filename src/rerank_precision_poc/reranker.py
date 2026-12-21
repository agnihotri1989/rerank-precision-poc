import math
import os
from dotenv import load_dotenv
from rerank_precision_poc.schemas import RankedDoc

load_dotenv()

class CohereReranker:
    """Option A (Cloud): Cohere Rerank v5 Fast — 32k context, Hindi+English support, zero GPU."""

    def __init__(self, model: str = "rerank-v5.0-fast") -> None:
        import cohere

        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY .env file mein missing hai!")
        self._client = cohere.ClientV2(api_key=api_key)
        self._model = model

    def rerank(self, query: str, candidates: list[RankedDoc], top_n: int = 3) -> list[RankedDoc]:
        response = self._client.rerank(
            model=self._model,
            query=query,
            documents=[c.text for c in candidates],
            top_n=top_n,
        )
        return [
            RankedDoc(
                doc_id=candidates[item.index].doc_id,
                text=candidates[item.index].text,
                score=round(float(item.relevance_score), 4),
                rank=new_rank,
                previous_rank=candidates[item.index].rank,
            )
            for new_rank, item in enumerate(response.results, start=1)
        ]

class BGEReranker:
    """Option B (Local / Free): BAAI/bge-reranker-v2-m3 — Open-source multilingual Cross-Encoder."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        from sentence_transformers import CrossEncoder

        # Pehli baar run hone par model (~2.2GB) Hugging Face se cache hoga
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[RankedDoc], top_n: int = 3) -> list[RankedDoc]:
        # Cross-Encoder har (query, document) pair ko EK SAATH padhta hai
        pairs = [(query, c.text) for c in candidates]
        raw_logits = self._model.predict(pairs)

        # Sigmoid formula raw scores (-10 se +10) ko clean 0.0–1.0 probability mein badalta hai
        scored = [
            (cand, round(1.0 / (1.0 + math.exp(-float(logit))), 4))
            for cand, logit in zip(candidates, raw_logits)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)

        return [
            RankedDoc(
                doc_id=cand.doc_id,
                text=cand.text,
                score=score,
                rank=new_rank,
                previous_rank=cand.rank,
            )
            for new_rank, (cand, score) in enumerate(scored[:top_n], start=1)
        ]