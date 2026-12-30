from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda
from dotenv import load_dotenv

load_dotenv()
def word_count(text):
    return len(text.split())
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

paraller_chain=RunnableParallel({
    'joke':RunnablePassthrough(),
    'count':RunnableLambda(word_count)
})

final_chain=RunnableSequence(joke_gen_chain,paraller_chain)

print(final_chain.invoke({'topic':'ai'}))