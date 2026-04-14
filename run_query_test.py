import chromadb

client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_collection("vedic_chart_chunks")

result = collection.query(
    query_texts=["career success and 10th house planets"],
    n_results=3
)

for doc, meta in zip(result["documents"][0], result["metadatas"][0]):
    print("=" * 80)
    print(meta)
    print(doc[:600])