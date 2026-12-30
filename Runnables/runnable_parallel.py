import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id='deepseek-ai/DeepSeek-V4-Flash-0731',
            task='text-generation',
            huggingfacehub_api_token=os.getenv('HUGGINGFACEHUB_ACCESS_TOKEN'),
)
model1=ChatGoogleGenerativeAI(model='gemini-3.5-flash')
model2=ChatHuggingFace(llm=llm)

promt1=PromptTemplate(
    template='generate a tweet about {topic}',
    input_variables=['topic']
)
promt2=PromptTemplate(
    template='generate a linked post {topic}',
    input_variables=['topic']
)

parser=StrOutputParser()

parallel_chain=RunnableParallel({
    'tweet': RunnableSequence(promt1,model1,parser),
    'linkedin':RunnableSequence(promt2,model2,parser)
})

result=parallel_chain.invoke({'topic':'ai'})

print(result['tweet'])
print(result['linkedin '])