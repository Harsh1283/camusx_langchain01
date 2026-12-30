from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda,RunnableBranch
from dotenv import load_dotenv

load_dotenv()
model=ChatGroq(model="openai/gpt-oss-120b")
promt1=PromptTemplate(
    template='write a detailed report on {topic}',
    input_variables=['topic']
)
promt2=PromptTemplate(
    template='summarize this detailed report {text}',
    input_variables=['text']
)

parser=StrOutputParser()


report_gen_chain=RunnableSequence(promt1,model,parser)

branch_chain=RunnableBranch(
    (lambda x : len(x.split())>300, RunnableSequence(promt2,model,parser)),
    RunnablePassthrough()
)

final_chain=RunnableSequence(report_gen_chain,branch_chain)

print(final_chain.invoke({'topic':'russia vs ukraine'}))
