from langchain_huggingface import HuggingFacePipeline , ChatHuggingFace
from langchain_core.prompts import PromptTemplate

llm=HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
        pipeline_kwargs=dict(
            temperature=0.5,
            max_new_tokens=100
        )
)

model=ChatHuggingFace(llm=llm)

template1=PromptTemplate(
    template='write a detailed report on {topic}',
    input_variables=['topic']
)

template2=PromptTemplate(
    template='write a 5 line summaru on the folloeing text \n {text}',
    input_variables=['text']
)

promt1=template1.invoke({'topic':'black hole'})
text=model.invoke(promt1)

promt2=template2.invoke({'text':text.content})

result=model.invoke(promt2)
print(result.content)