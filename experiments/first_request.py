from google import genai

client = genai.Client(
    vertexai=True, project="agentic-threat-hunter-fm", location="global"
)

response = client.models.generate_content(
    model="gemini-3.1-flash-lite",
    contents="My name is Francisco and I am developing a cybersecurity agent. Reply only with OK.",
)

print(f"Response: {response.text}")
print(f"Response candidates: {response.candidates}")
print(f"Response usage: {response.usage_metadata}")
print(f"Response type: {type(response)}")

response = client.models.generate_content(
    model="gemini-3.1-flash-lite", contents="What is my name and what am I developing?"
)

print(f"Response: {response.text}")
print(f"Response candidates: {response.candidates}")
print(f"Response usage: {response.usage_metadata}")
print(f"Response type: {type(response)}")
