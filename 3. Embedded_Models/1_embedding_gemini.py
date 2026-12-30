from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings=GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    output_dimensionality=32
    )
 
doc=[
    "langchain is not much hard to learn ",
    "delhi is capital of india",
    "campusx is good teacher"
]
# result=embeddings.embed_query("Delhi is capital of india")
result=embeddings.embed_documents(doc)
print(result)