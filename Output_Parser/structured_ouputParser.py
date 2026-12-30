import os
from langchain_huggingface import ChatHuggingFace , HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id='deepseek-ai/DeepSeek-V4-Flash-0731',
    task='text-generation',
    huggingfacehub_api_token=os.getenv('HUGGINGFACEHUB_ACCESS_TOKEN'),
)


model=ChatHuggingFace(llm=llm)

response_schemas = [
    ResponseSchema(name='fact1', description='The first fact about the topic.'),
    ResponseSchema(name='fact2', description='The second fact about the topic.'),
    ResponseSchema(name='fact3', description='The third fact about the topic.'),
]
parser = StructuredOutputParser.from_response_schemas(response_schemas)

template=PromptTemplate(
    template='Give 3 facts about the {topic}.\n{format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

# promt=template.invoke({'topic':'black hole'})

# result=model.invoke(promt)

# final_result=parser.parse(result.content)

chain= template | model | parser 

final_result=chain.invoke({'topic':'black hole'})

print(final_result)