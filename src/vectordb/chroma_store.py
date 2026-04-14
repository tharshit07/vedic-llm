import chromadb

class VedicVectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="data/chroma")
        self.collection = self.client.get_or_create_collection("vedic_chart_chunks")

    def add_chunks(self, chunks):
        for i, chunk in enumerate(chunks):
            doc = chunk.to_chroma_dict(f"chunk_{i}")
            self.collection.add(
                ids=[doc["id"]],
                documents=[chunk.text],
                metadatas=[doc["metadata"]],
            )

    def collection_stats(self):
        return {"total_chunks": self.collection.count()}
    
    def query(
    self,
    question: str,
    chart_name: str | None = None,
    house: int | None = None,
    planet: str | None = None,
    top_k: int = 5,
    score_threshold: float | None = None,
    ):
        result = self.collection.query(
            query_texts=[question],
            n_results=top_k
        )

        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]

        results = []

        for doc, meta, dist in zip(docs, metas, dists):
            score = 1 - dist if dist is not None else 0.0

            # local python-side filtering
            if chart_name and meta.get("chart_name") != chart_name:
                continue
            if house and str(meta.get("house")) != str(house):
                continue
            if planet and meta.get("planet") != planet.lower():
                continue
            if score_threshold is not None and score < score_threshold:
                continue

            results.append({
                "text": doc,
                "metadata": meta,
                "score": score,
            })

        return results