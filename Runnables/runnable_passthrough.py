from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b")

promt1=PromptTemplate(
    template='generate a joke about {topic}',
    input_variables=['topic']
)
promt2=PromptTemplate(
    template='generate a explnation of this joke {topic}',
    input_variables=['topic']
)

parser=StrOutputParser()

joke_gen_chain=RunnableSequence(promt1,model,parser)

parallel_chain=RunnableParallel({
    'joke':RunnablePassthrough(),
    'explantion':RunnableSequence(promt2,model,parser)
})

final_chain=RunnableSequence(joke_gen_chain,parallel_chain)

print(final_chain.invoke({'topic':'cricket'}))