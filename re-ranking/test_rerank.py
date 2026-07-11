from utils.reranker import Reranker

reranker=Reranker()

query="How does HPA work?"

chunks=[
    "Kubernetes is a container orchestration platform.",
    "Horizontal Pod Autoscaler scales pods when CPU usage increases.",
    "Docker images contain application dependencies."
]

results=reranker.rerank(query, chunks)

for r in results:
    print(r["score"])
    print(r["chunk"])
    print()