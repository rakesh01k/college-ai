# CollegeSage is an AI bot that:

#1 takes a raw para about a college
#2 Extracts important structured info
#3 Generates a clean summary
#4 Returns it in a JSON format


from dotenv import load_dotenv
load_dotenv()

from typing import List, Optional
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI


model = ChatMistralAI(model="mistral-small-2603")


# Pydantic Schema
class College(BaseModel):
    name: str
    established_year: Optional[str] = None
    location: Optional[str] = None
    country: Optional[str] = None
    affiliation: Optional[str] = None
    accreditation: Optional[str] = None
    courses_offered: List[str] = []
    departments: List[str] = []
    fees: Optional[str] = None
    ranking: Optional[str] = None
    admission_criteria: Optional[str] = None
    website: Optional[str] = None
    contact_info: Optional[str] = None
    overview: str


# Parser
parser = PydanticOutputParser(
    pydantic_object=College
)


# Prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are CollegeSage, an AI assistant specialized in analyzing colleges and universities.

Your task is to take raw, unstructured information about a college and
transform it into structured JSON data.

Follow these rules:

1. Extract information only from the provided text.
2. Do not invent information.
3. If information is missing, use null or an empty list where appropriate.
4. Generate a clean and concise overview.
5. Return the result according to these formatting instructions:

{format_instructions}
"""
    ),
    (
        "human",
        """
Analyze the following raw college information:

{college_text}
"""
    )
])


para = input("Give your para about the college: ")


final_prompt = prompt.invoke({
    "college_text": para,
    "format_instructions": parser.get_format_instructions()
})


res = model.invoke(final_prompt)

# Convert model output into a Pydantic object
college = parser.parse(res.content)

# JSON output
print(college.model_dump_json(indent=2))
