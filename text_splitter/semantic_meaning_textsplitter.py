import os
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = HuggingFaceEndpointEmbeddings(
    model="tencent/WeMM-Embedding-9B",
    task="feature-extraction",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

text="""The Great Barrier Reef is the world's largest coral reef system, stretching over 2,300 kilometers off the coast of Australia. It is home to thousands of unique marine species, including sea turtles, reef sharks, and vibrant coral polyps that are highly sensitive to rising ocean temperatures. Meanwhile, quantum computing relies on qubits rather than traditional bits to process complex data. By utilizing the principles of superposition and entanglement, these advanced machines can execute calculations at speeds completely unimaginable with classical supercomputers.

On the culinary side, traditional Italian espresso requires forcing hot water through finely-ground coffee beans at nine bars of pressure. This specific extraction process extracts the aromatic oils to produce a thick, concentrated beverage topped with a signature hazelnut-colored foam called crema.
"""

splitter=SemanticChunker(
    embeddings,breakpoint_threshold_type="standard_deviation",breakpoint_threshold_amount=1
)
docs=splitter.create_documents([text])
print(len(docs))
print(docs)