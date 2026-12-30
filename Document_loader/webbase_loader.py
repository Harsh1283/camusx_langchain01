from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b")

promt=PromptTemplate(
    template="answer the following wuestion \n {questions} from following text \n{text}",
    input_variables=['questions','text']
)
url='https://docs.langchain.com/oss/openwiki/overview'
loader=WebBaseLoader(url)

docs=loader.load()
parser=StrOutputParser()

chain=promt | model | parser 

print(chain.invoke({'questions':'what is openwiki capabilities','text':docs[0].page_content}))


# print(docs[0].page_content)