from langchain_huggingface import HuggingFaceEmbeddings

embedding=HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

query_text="delhi is capital of india"

result=embedding.embed_query(query_text)

print(str(result))