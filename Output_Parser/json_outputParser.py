from langchain_huggingface import HuggingFacePipeline , ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser


llm=HuggingFacePipeline.from_model_id(
   model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
   task='text-generation' ,
    pipeline_kwargs=dict(
               temperature=0.5,
               max_new_tokens=100
           )
)

model=ChatHuggingFace(llm=llm)

parser=JsonOutputParser()

template=PromptTemplate(
    template='give me the age , name ,city of fictional person \n {format_instruction}',
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

promt=template.format()
result=model.invoke(promt)
final_result=parser.parse(result.content)

# chain=template | model | parser

# final_result=chain.invoke({})  # not working with this tinylama 
print(final_result)