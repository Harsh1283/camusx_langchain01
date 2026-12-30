from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader



pdf_path=Path(__file__).with_name("agora.pdf")
loader=PyPDFLoader(str(pdf_path))
docs=loader.load()

print(len(docs))
print(docs[0].page_content)
