import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import ChatHuggingFace ,HuggingFaceEndpoint
from langchain_core.runnables import RunnableParallel ,RunnableBranch,RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel , Field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-3.5-flash")

class Feedback(BaseModel):
    
    sentiment:Literal['positive','negative']=Field(description='give the sentiment of the feedback')


parser=StrOutputParser()
parser2=PydanticOutputParser(pydantic_object=Feedback)

promt1=PromptTemplate(
    template="classify the senitemnet of follwing text into  postive and negative \n {feedback} \n {format_instruction}",
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)

classifier_chain= promt1 | model | parser2

promt2=PromptTemplate(
    template='write an appropriate response to this positive feedback \n{feedback}',
    input_variables=['feedback']
)
promt3=PromptTemplate(
    template='write an appropriate response to this negative feedback \n{feedback}',
    input_variables=['feedback']
)

branch_chain=RunnableBranch(
    (lambda x:x.sentiment == 'positive', promt2 | model |parser),
    (lambda x:x.sentiment == 'negative', promt3 | model |parser),
    RunnableLambda(lambda x :"could not find sentiment")
)

chain=classifier_chain | branch_chain

print(chain.invoke({'feedback':'this is terrible phone'}))