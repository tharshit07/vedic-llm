from src.parser.chart_parser import VedicChartParser
from src.chunker.chart_chunker import NatalChartChunker

parser = VedicChartParser()
chunker = NatalChartChunker()

chart = parser.parse(
    name="Harshit",
    year=1998,
    month=8,
    day=15,
    hour=10,
    minute=30,
    city="Mumbai",
    nation="IN"
)

chunks = chunker.chunk_all(chart)

for i, chunk in enumerate(chunks):
    doc = chunk.to_chroma_dict(f"harshit_{i}")
    print(doc["id"], doc["metadata"])