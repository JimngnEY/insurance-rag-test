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


def count_filter(label: str, filter_expr: str) -> None:
    results = search_client.search(
        search_text="*",
        filter=filter_expr,
        top=0,
        include_total_count=True,
    )

    print(f"{label}: {results.get_count()}")


def main() -> None:
    print(f"Index: {AZURE_SEARCH_INDEX_NAME}")

    count_filter(
        "All records",
        "id ne null",
    )

    count_filter(
        "Narrative records",
        "record_type eq 'narrative'",
    )

    count_filter(
        "Table block records",
        "record_type eq 'table_block'",
    )

    count_filter(
        "Table row records",
        "record_type eq 'table_row'",
    )

    count_filter(
        "Priority 100 records",
        "answer_priority eq 100",
    )

    count_filter(
        "Priority 50 records",
        "answer_priority eq 50",
    )

    count_filter(
        "Priority 10 records",
        "answer_priority eq 10",
    )

    count_filter(
        "Table rows with policy_number",
        "record_type eq 'table_row' and policy_number ne null",
    )

    count_filter(
        "Table rows with normalized coverage",
        "record_type eq 'table_row' and coverage_type_normalized ne ''",
    )

    count_filter(
        "Table rows with numeric limits",
        "record_type eq 'table_row' and limit_amount_number ne null",
    )

    count_filter(
        "Table rows with numeric deductibles",
        "record_type eq 'table_row' and deductible_amount_number ne null",
    )


if __name__ == "__main__":
    main()
    