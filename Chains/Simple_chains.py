from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-3.5-flash")

template=PromptTemplate(
    template="Generate a 5 points  of this {topic}",
    input_variables=['topic']
)

parser=StrOutputParser()

chain=template | model | parser

final_result=chain.invoke({'topic':'ai hardware'})
print(final_result)

# chain.get_graph().print_ascii()