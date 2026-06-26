import os
from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient

load_dotenv()

AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_ADMIN_KEY = os.getenv("AZURE_SEARCH_ADMIN_KEY")
AZURE_SEARCH_INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME")

search_client = SearchClient(
    endpoint=AZURE_SEARCH_ENDPOINT,
    index_name=AZURE_SEARCH_INDEX_NAME,
    credential=AzureKeyCredential(AZURE_SEARCH_ADMIN_KEY),
)

def main():
    print("Finding documents to delete...")

    results = search_client.search(
        search_text="*",
        select=["id"],
        top=1000,
        include_total_count=True,
    )

    docs_to_delete = [{"id": doc["id"]} for doc in results]

    print(f"Found {len(docs_to_delete)} documents locally in this delete batch.")

    if not docs_to_delete:
        print("No documents found.")
        return

    batch_size = 100

    for start in range(0, len(docs_to_delete), batch_size):
        batch = docs_to_delete[start:start + batch_size]
        delete_results = search_client.delete_documents(documents=batch)

        succeeded = sum(1 for result in delete_results if result.succeeded)
        print(
            f"Deleted batch {(start // batch_size) + 1}: "
            f"{succeeded}/{len(batch)} succeeded"
        )

    print("Delete complete.")

if __name__ == "__main__":
    main()