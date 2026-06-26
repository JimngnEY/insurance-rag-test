import os

from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SimpleField,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    VectorSearch,
    HnswAlgorithmConfiguration,
    HnswParameters,
    VectorSearchProfile,
    SemanticConfiguration,
    SemanticPrioritizedFields,
    SemanticField,
    SemanticSearch,
)


load_dotenv()

AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_ADMIN_KEY = os.getenv("AZURE_SEARCH_ADMIN_KEY")

V2_INDEX_NAME = "insurance-policy-index-v2"


if not AZURE_SEARCH_ENDPOINT:
    raise ValueError("Missing AZURE_SEARCH_ENDPOINT in .env")

if not AZURE_SEARCH_ADMIN_KEY:
    raise ValueError("Missing AZURE_SEARCH_ADMIN_KEY in .env")


index_client = SearchIndexClient(
    endpoint=AZURE_SEARCH_ENDPOINT,
    credential=AzureKeyCredential(AZURE_SEARCH_ADMIN_KEY),
)


def index_exists(index_name: str) -> bool:
    existing_names = [index.name for index in index_client.list_indexes()]
    return index_name in existing_names


def build_v2_index() -> SearchIndex:
    fields = [
        SimpleField(
            name="id",
            type=SearchFieldDataType.String,
            key=True,
            filterable=True,
        ),

        SearchableField(
            name="source_file",
            type=SearchFieldDataType.String,
            filterable=True,
            sortable=True,
            facetable=True,
        ),

        SearchableField(
            name="source_url",
            type=SearchFieldDataType.String,
            filterable=True,
        ),

        SimpleField(
            name="page_number",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            facetable=True,
        ),

        SimpleField(
            name="chapter_number",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            facetable=True,
        ),

        # New v2 field.
        # This is the business-facing alias for chapter_number.
        SimpleField(
            name="policy_number",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            facetable=True,
        ),

        SearchableField(
            name="chapter_title",
            type=SearchFieldDataType.String,
            filterable=True,
            sortable=True,
        ),

        SearchableField(
            name="section_heading",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),

        SimpleField(
            name="record_type",
            type=SearchFieldDataType.String,
            filterable=True,
            sortable=True,
            facetable=True,
        ),

        SearchableField(
            name="exposure_type",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),

        SearchableField(
            name="coverage_type",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),

        # New v2 field.
        # Example:
        # Fire -> fire
        # Flood -> flood
        # Cyber -> cyber
        SearchableField(
            name="coverage_type_normalized",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),

        SimpleField(
            name="limit_amount_text",
            type=SearchFieldDataType.String,
            filterable=True,
        ),

        SimpleField(
            name="limit_amount_number",
            type=SearchFieldDataType.Double,
            filterable=True,
            sortable=True,
            facetable=True,
        ),

        SimpleField(
            name="deductible_amount_text",
            type=SearchFieldDataType.String,
            filterable=True,
        ),

        SimpleField(
            name="deductible_amount_number",
            type=SearchFieldDataType.Double,
            filterable=True,
            sortable=True,
            facetable=True,
        ),

        SimpleField(
            name="row_index",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
        ),

        # New v2 field.
        # Suggested convention:
        # table_row = 100
        # table_block = 50
        # narrative = 10
        SimpleField(
            name="answer_priority",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            facetable=True,
        ),

        SearchableField(
            name="table_markdown",
            type=SearchFieldDataType.String,
        ),

        SearchableField(
            name="content",
            type=SearchFieldDataType.String,
        ),

        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=1536,
            vector_search_profile_name="vector-profile",
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(
                name="hnsw-config",
                parameters=HnswParameters(
                    metric="cosine",
                ),
            )
        ],
        profiles=[
            VectorSearchProfile(
                name="vector-profile",
                algorithm_configuration_name="hnsw-config",
            )
        ],
    )

    semantic_search = SemanticSearch(
        configurations=[
            SemanticConfiguration(
                name="semantic-config",
                prioritized_fields=SemanticPrioritizedFields(
                    title_field=SemanticField(field_name="chapter_title"),
                    content_fields=[
                        SemanticField(field_name="content"),
                        SemanticField(field_name="table_markdown"),
                    ],
                    keywords_fields=[
                        SemanticField(field_name="coverage_type"),
                        SemanticField(field_name="coverage_type_normalized"),
                        SemanticField(field_name="exposure_type"),
                        SemanticField(field_name="section_heading"),
                    ],
                ),
            )
        ]
    )

    return SearchIndex(
        name=V2_INDEX_NAME,
        fields=fields,
        vector_search=vector_search,
        semantic_search=semantic_search,
    )


def main() -> None:
    print(f"Target v2 index: {V2_INDEX_NAME}")

    if index_exists(V2_INDEX_NAME):
        print(f"Index already exists: {V2_INDEX_NAME}")
        print("No changes were made.")
        return

    index = build_v2_index()
    index_client.create_index(index)

    print(f"Created index successfully: {V2_INDEX_NAME}")


if __name__ == "__main__":
    main()