from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader ,PyPDFLoader

pdf_folder=Path(__file__).parent / "gen ai"
loader=DirectoryLoader(
    path=str(pdf_folder),
    glob="*.pdf",
    loader_cls=PyPDFLoader
)

docs=loader.lazy_load()

# print("content \n",docs[20].page_content)
# print("Meta data \n ",docs[20].metadata)
# print(len(docs))

for documents in docs:
    print(documents.metadata)