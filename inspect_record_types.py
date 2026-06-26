import os
from collections import Counter
from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient

load_dotenv()

client = SearchClient(
    endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
    index_name=os.getenv("AZURE_SEARCH_INDEX_NAME"),
    credential=AzureKeyCredential(os.getenv("AZURE_SEARCH_ADMIN_KEY")),
)

results = client.search(
    search_text="*",
    top=1000,
    include_total_count=True,
    select=[
        "id",
        "record_type",
        "coverage_type",
        "limit_amount_text",
        "deductible_amount_text",
        "content",
    ],
)

counter = Counter()
examples = {}

print("Total count:", results.get_count())

for doc in results:
    rt = doc.get("record_type", "<MISSING>")
    counter[rt] += 1

    if rt not in examples:
        examples[rt] = doc

print("\nRecord type counts:")
for k, v in counter.items():
    print(f"{repr(k)}: {v}")

print("\nExamples:")
for rt, doc in examples.items():
    print("\n---")
    print("record_type:", repr(rt))
    print("id:", doc.get("id"))
    print("coverage_type:", doc.get("coverage_type"))
    print("limit:", doc.get("limit_amount_text"))
    print("deductible:", doc.get("deductible_amount_text"))
    print("content:", doc.get("content")[:500] if doc.get("content") else "")