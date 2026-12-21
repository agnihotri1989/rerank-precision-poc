from rich.console import Console
from rich.table import Table
from rerank_precision_poc.retriever import fast_stage1_retrieve
from rerank_precision_poc.reranker import CohereReranker
from rerank_precision_poc.schemas import RankedDoc, Document


console = Console()


def show_table(title: str, results: list[RankedDoc], show_jump: bool = False) -> None:
    table = Table(title=title)
    table.add_column("Rank", style="cyan", justify="center")
    if show_jump:
        table.add_column("Jump", style="magenta", justify="center")
    table.add_column("Doc ID", style="yellow")
    table.add_column("Score", justify="right", style="green")
    table.add_column("Document Text", style="white", max_width=58)

    for r in results:
        row = [f"#{r.rank}"]
        if show_jump and r.previous_rank is not None:
            diff = r.previous_rank - r.rank
            arrow = f"+{diff} UP" if diff > 0 else (f"{diff} DOWN" if diff < 0 else "SAME")
            row.append(arrow)
        row.extend([r.doc_id, f"{r.score:.4f}", r.text])
        table.add_row(*row)

    console.print(table)
    console.print()

def main() -> None:
    docs = [
        Document(
            doc_id="DOC-TRAP-1",
            text="UPI autopay penalty alert: Account mein kam balance hone par bank ₹250 bounce penalty lagata hai.",
        ),
        Document(
            doc_id="DOC-TRAP-2",
            text="UPI autopay kaise set karein: App kholein, mandate approve karein aur monthly limit fix karein.",
        ),
        Document(
            doc_id="DOC-TRAP-3",
            text="Credit card late payment par ₹500 penalty aur 3% interest lagta hai, UPI par nahi.",
        ),
        Document(
            doc_id="DOC-GOLD-ANSWER",
            text="Subscription revoke ya band karna 100% free hai — customer kabhi bhi bina kisi charge ke mandate stop kar sakta hai.",
        ),
        Document(
            doc_id="DOC-NOISE-5",
            text="FASTag recharge ke liye UPI autopay enable karne par ₹50 cashback milega.",
        ),
    ]

    query = "Kya UPI autopay cancel karne par koi penalty lagti hai?"
    console.print(f"\n[bold cyan]User Query:[/bold cyan] {query}\n")

    # Stage 1: Fast Retrieval (Notice karein: DOC-GOLD-ANSWER neeche dab jayega!)
    stage1_hits = fast_stage1_retrieve(query=query, docs=docs, top_k=5)
    show_table("STAGE 1: Fast Retriever (Keyword/Surface Trap!)", stage1_hits)

    # Stage 2: Cross-Encoder Reranking
    # Local BGE chalane ke liye bas CohereReranker() ki jagah BGEReranker() likh dein!
    reranker = CohereReranker()
    # reranker = BGEReranker()

    stage2_hits = reranker.rerank(query=query, candidates=stage1_hits, top_n=3)
    show_table("STAGE 2: Cross-Encoder Reranked (Precision Boosted!)", stage2_hits, show_jump=True)

if __name__ == "__main__":
    main()