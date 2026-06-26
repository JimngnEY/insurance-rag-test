import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_KEY"),
)

response = client.embeddings.create(
    model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
    input="Flood coverage deductible for policy 10"
)

vector = response.data[0].embedding

print("Embedding generated successfully.")
print("Vector length:", len(vector))
print("First 5 numbers:", vector[:5])