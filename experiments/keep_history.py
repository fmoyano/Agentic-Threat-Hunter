from google import genai
from google.genai import types

client = genai.Client(
    vertexai=True, project="agentic-threat-hunter-fm", location="global"
)

accumulated_contents: list[types.Content] = [
    types.UserContent(
        parts=[
            types.Part.from_text(
                text="My name is Francisco and I am developing a cybersecurity agent. Reply only with OK."
            )
        ]
    )
]

response = client.models.generate_content(
    model="gemini-3.1-flash-lite", contents=accumulated_contents
)

accumulated_contents.append(response.candidates[0].content)
print(f"Response: {response.text}")
print(f"Response usage: {response.usage_metadata}")

accumulated_contents.append(
    types.UserContent(
        parts=[types.Part.from_text(text="What is my name and what am I developing?")]
    )
)

response = client.models.generate_content(
    model="gemini-3.1-flash-lite", contents=accumulated_contents
)

print(f"Response: {response.text}")
print(f"Response usage: {response.usage_metadata}")
