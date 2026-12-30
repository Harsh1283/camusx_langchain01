from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict , Optional , Literal,Annotated
from dotenv import load_dotenv

load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-3.5-flash")

# class Review(TypedDict):
#     summary:Annotated[str,"a brief summary of the review"]
#     pros:list[str]
#     cons:list[str]
#     key_points:list[str]
#     entities:list[str]
#     sentiment:Literal['pos','neg','neu']
#     confidence:float
#     missing_info:list[str]
#Schema
json_schema={
  "title": "ExtractionResult",
  "description": "Schema for extracting structured information from text",
  "type": "object",
  "properties": {
    "summary": {
      "type": "string",
      "description": "A concise summary of the text"
    },
    "pros": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "Positive points, benefits, strengths, or advantages"
    },
    "cons": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "Negative points, drawbacks, weaknesses, or disadvantages"
    },
    "key_points": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "The most important points from the text"
    },
    "entities": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "Important people, companies, products, technologies, or named entities"
    },
    "sentiment": {
      "type": "string",
      "enum": [
        "positive",
        "negative",
        "neutral"
      ],
      "description": "Overall sentiment of the text"
    },
    "confidence": {
      "type": "number",
      "description": "Confidence score between 0 and 1"
    },
    "missing_information": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "Useful information that is missing from the text"
    }
  },
  "required": [
    "summary",
    "pros",
    "cons",
    "key_points",
    "entities",
    "sentiment",
    "confidence"
  ]
}
    
structured_model = model.with_structured_output(json_schema)

result=structured_model.invoke(""" I recently switched from using Notion to Obsidian for managing my notes and research. At first, I wasn't sure about the change because Obsidian has a steeper learning curve and requires some time to understand plugins, templates, and the overall workflow.

The biggest advantage for me is that Obsidian stores everything locally as Markdown files, so I don't have to worry as much about vendor lock-in or losing access to my notes if the service goes down. The linking system is also excellent. I can connect related notes using backlinks, which has made it much easier to organize research and discover connections between ideas.

Another positive is the huge plugin ecosystem. There are plugins for calendars, task management, AI features, databases, and many other things. However, this is also a downside because it can be overwhelming for new users. Some plugins are poorly maintained, and after a plugin stops being updated, parts of your workflow may break.

Compared with Notion, Obsidian is less polished when it comes to real-time collaboration. Notion is much better if you're working on documents with a team because multiple people can edit the same page simultaneously. Obsidian does have collaboration options, but they aren't as seamless.

Performance is another area where Obsidian performs well. Even with thousands of notes, the application generally feels fast because the files are stored locally. Notion can feel slower when working with very large workspaces or when the internet connection is poor.

Pricing is reasonable for personal use. The core application is free, although some features such as official sync require a paid subscription. Notion also has a free plan, but advanced features and larger team requirements can increase the cost.

Overall, I would recommend Obsidian for developers, researchers, writers, and people who care about owning their data. For teams that need sophisticated collaboration and an easy-to-use interface out of the box, I would probably choose Notion instead. """)

print(result)