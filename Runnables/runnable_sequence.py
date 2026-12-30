from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence

load_dotenv()

promt=PromptTemplate(
    template='write a joke about {topic}',
    input_variables=['topic']
)

llm=ChatGoogleGenerativeAI(model='gemini-3.5-flash')

parser=StrOutputParser()

chain=RunnableSequence(promt,llm,parser)

print(chain.invoke({'topic':'ai'}))