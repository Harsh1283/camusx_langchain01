from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()



poem_path = Path(__file__).with_name("poem.txt")
loader = TextLoader(str(poem_path))
docs = loader.load

model=ChatGroq(model="openai/gpt-oss-120b")

promt=PromptTemplate(
    template="summarize the given poem  - \n {text}",
    input_variables=['text']
)

parser=StrOutputParser()

chain = promt | model | parser

print(chain.invoke({'text':docs[0].page_content}))

# print(docs[0].page_content)