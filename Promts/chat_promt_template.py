from langchain_core.prompts import ChatPromptTemplate

chat_template=ChatPromptTemplate([
    ('system','You are helpful {domain} assistant'),
    ('human','Explain in simple terms , what is {topic}')
])

promt=chat_template.invoke({'domain':'cricket','topic':'boundary'})

print(promt)