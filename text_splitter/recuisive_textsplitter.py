from langchain_text_splitters import RecursiveCharacterTextSplitter

text="""
One of the most powerful LLM-based applications are sophisticated question-answering (Q&A) chatbots which augment LLMs by providing it with inference-time access to a set of data. This might be private data, recent data, or data that is not part of the training data the LLM is trained on. These applications use a technique known as Retrieval Augmented Generation, or RAG.
Deep Agents gives you primitives for RAG: custom retrieval tools, a filesystem backend, subagents, skills, and grading rubrics. You can combine them in different ways depending on your corpus size, latency requirements, and how strictly answers must be grounded in source data.
This guide introduces several RAG patterns and walks through one end-to-end example: a documentation Q&A agent that indexes a subset of docs.langchain.com, retrieves relevant chunks at query time, offloads them to the filesystem, and delegates analysis to subagents so the orchestrator context stays clean.
​
RAG patterns
Deep Agents allows you to orchestrate retrieval, analysis, and synthesis in several ways:
Skills-guided retrieval: The user asks a question. The agent loads a relevant skill that describes how to search your corpus (which index to use, query formulation, citation format). The agent calls your retrieval tool following that guidance, then synthesizes an answer.
Rubric-checked grounding: The user asks a question. The agent retrieves evidence and drafts an answer. A grader sub-agent, configured with RubricMiddleware, evaluates whether the response is grounded in the retrieved source material. The agent revises until the rubric passes or an iteration cap is reached.
Todo-driven investigation: The user asks a question. If you opt into task planning, the agent uses the planning tool to create a todo list of documentation pages or search queries to investigate. It retrieves results for each item, then synthesizes a response from the collected evidence.
Retrieve, offload, and delegate: The user asks a question. The agent retrieves matching chunks and writes them to the filesystem backend rather than keeping full text in the orchestrator context. Subagents read, search, and summarize individual files in parallel. For large documents, the agent can paginate through files with built-in search tools or run a code interpreter to produce tables, timelines, or visuals from source data.
"""
splitter=RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0
)

result=splitter.split_text(text)

print(len(result))
print(result[1])