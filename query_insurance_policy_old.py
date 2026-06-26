import os
import re
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import OpenAI


load_dotenv()

AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_ADMIN_KEY = os.getenv("AZURE_SEARCH_ADMIN_KEY")
AZURE_SEARCH_INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME")

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

# Optional chat deployment if/when you add answer synthesis.
# You said this exists in Foundry.
AZURE_OPENAI_CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-oss-120b")


search_client = SearchClient(
    endpoint=AZURE_SEARCH_ENDPOINT,
    index_name=AZURE_SEARCH_INDEX_NAME,
    credential=AzureKeyCredential(AZURE_SEARCH_ADMIN_KEY),
)

openai_client = OpenAI(
    base_url=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
)


KNOWN_COVERAGES = [
    "Fire",
    "Flood",
    "Cyber",
    "Liability",
    "Earthquake",
    "Windstorm",
]


def get_embedding(text: str) -> List[float]:
    response = openai_client.embeddings.create(
        model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        input=text,
    )
    return response.data[0].embedding

def odata_escape_string(value: str) -> str:
    """
    Escapes single quotes for OData string literals.

    Example:
    Bob's Coverage -> Bob''s Coverage
    """
    return value.replace("'", "''")


def build_policy_or_filter(policy_numbers: List[int]) -> str:
    """
    Builds numeric OR filter for chapter_number.

    Example:
    [1, 5, 6] -> "(chapter_number eq 1 or chapter_number eq 5 or chapter_number eq 6)"
    """
    if not policy_numbers:
        return ""

    parts = [f"chapter_number eq {int(policy_number)}" for policy_number in policy_numbers]
    return "(" + " or ".join(parts) + ")"


def extract_policy_numbers(question: str) -> List[int]:
    """
    Extracts policy/chapter numbers from questions.

    Examples:
    policy 6 -> [6]
    policies 1, 5, and 6 -> [1, 5, 6]
    chapters 1 and 3 -> [1, 3]
    """
    numbers = []

    # Capture explicit policy/chapter references first.
    matches = re.findall(
        r"\b(?:policy|policies|chapter|chapters)\s+([0-9,\sand]+)",
        question,
        flags=re.IGNORECASE,
    )

    for match in matches:
        for num in re.findall(r"\d+", match):
            numbers.append(int(num))

    # Deduplicate while preserving order.
    deduped = []
    for n in numbers:
        if n not in deduped:
            deduped.append(n)

    return deduped


def extract_coverage(question: str) -> Optional[str]:
    for coverage in KNOWN_COVERAGES:
        if re.search(rf"\b{re.escape(coverage)}\b", question, re.IGNORECASE):
            return coverage
    return None

def odata_escape_string(value: str) -> str:
    """
    Escapes single quotes for OData string literals.

    Example:
    Bob's Coverage -> Bob''s Coverage
    """
    return value.replace("'", "''")


def print_retrieved_records(records: List[Dict[str, Any]]) -> None:
    """
    Prints retrieved records in a readable way.

    Handles both:
    - table_row records
    - narrative records
    """
    if not records:
        print("No matching records were retrieved.")
        print("I will not infer values that were not present in retrieved records.")
        return

    for i, record in enumerate(records, start=1):
        record_type = record.get("record_type", "")

        print(f"\nResult {i}")
        print(f"Record type: {record_type}")
        print(f"Policy/Chapter: {record.get('chapter_number')}")
        print(f"Page: {record.get('page_number')}")
        print(f"Section: {record.get('section_heading')}")
        print(f"Source file: {record.get('source_file')}")

        if record_type == "table_row":
            print(f"Coverage: {record.get('coverage_type')}")
            print(f"Limit: {record.get('limit_amount_text')}")
            print(f"Deductible: {record.get('deductible_amount_text')}")

        if record.get("exposure_type"):
            print(f"Exposure: {record.get('exposure_type')}")

        print(f"Content: {record.get('content')}")


def search_coverage_in_policy(policy_number: int, coverage: str, top: int = 20) -> List[Dict[str, Any]]:
    """
    Handles:
    What are the Flood limits and deductibles for policy 6?
    List all Cyber coverage rows in policy 3.
    """
    filter_expr = (
        f"record_type eq 'table_row' "
        f"and chapter_number eq {policy_number} "
        f"and coverage_type eq '{coverage}'"
    )

    results = search_client.search(
        search_text=coverage,
        filter=filter_expr,
        top=top,
        select=[
            "source_file",
            "page_number",
            "chapter_number",
            "chapter_title",
            "section_heading",
            "coverage_type",
            "limit_amount_text",
            "limit_amount_number",
            "deductible_amount_text",
            "deductible_amount_number",
            "content",
        ],
    )

    return [dict(r) for r in results]

def search_coverage_across_policies(
    policy_numbers: List[int],
    coverage: str,
    top: int = 50,
) -> List[Dict[str, Any]]:
    """
    Handles:
    Compare Fire deductibles across policies 1, 5, and 6.

    Uses numeric OR filters because chapter_number is numeric.
    """
    if not policy_numbers:
        return []

    safe_coverage = odata_escape_string(coverage)
    policy_filter = build_policy_or_filter(policy_numbers)

    exact_filter = (
        f"record_type eq 'table_row' "
        f"and {policy_filter} "
        f"and coverage_type eq '{safe_coverage}'"
    )

    print("DEBUG Azure Search exact compare filter:")
    print(exact_filter)

    exact_results = search_client.search(
        search_text=coverage,
        filter=exact_filter,
        top=top,
        select=[
            "source_file",
            "page_number",
            "chapter_number",
            "chapter_title",
            "section_heading",
            "record_type",
            "exposure_type",
            "coverage_type",
            "limit_amount_text",
            "limit_amount_number",
            "deductible_amount_text",
            "deductible_amount_number",
            "content",
        ],
        order_by=["chapter_number asc", "page_number asc", "row_index asc"],
    )

    rows = [dict(result) for result in exact_results]

    if rows:
        return rows

    print("No exact coverage_type matches found. Trying broader compare search...")

    fallback_filter = (
        f"record_type eq 'table_row' "
        f"and {policy_filter}"
    )

    print("DEBUG Azure Search fallback compare filter:")
    print(fallback_filter)

    fallback_results = search_client.search(
        search_text=coverage,
        filter=fallback_filter,
        top=top,
        select=[
            "source_file",
            "page_number",
            "chapter_number",
            "chapter_title",
            "section_heading",
            "record_type",
            "exposure_type",
            "coverage_type",
            "limit_amount_text",
            "limit_amount_number",
            "deductible_amount_text",
            "deductible_amount_number",
            "content",
        ],
        order_by=["chapter_number asc", "page_number asc", "row_index asc"],
    )

    return [dict(result) for result in fallback_results]
def search_largest_limit_in_policy(
    policy_number: int,
    top: int = 5,
) -> List[Dict[str, Any]]:
    """
    Handles:
    Which coverage type has the largest limit in policy 6?
    """
    filter_expr = (
        f"record_type eq 'table_row' "
        f"and chapter_number eq {int(policy_number)} "
        f"and limit_amount_number ne null"
    )

    print("DEBUG Azure Search largest-limit filter:")
    print(filter_expr)

    results = search_client.search(
        search_text="*",
        filter=filter_expr,
        top=top,
        select=[
            "source_file",
            "page_number",
            "chapter_number",
            "chapter_title",
            "section_heading",
            "record_type",
            "exposure_type",
            "coverage_type",
            "limit_amount_text",
            "limit_amount_number",
            "deductible_amount_text",
            "deductible_amount_number",
            "content",
        ],
        order_by=["limit_amount_number desc"],
    )

    return [dict(result) for result in results]
def hybrid_search_narrative(question: str, top: int = 8) -> List[Dict[str, Any]]:
    """
    Handles narrative questions like:
    Summarize underwriting considerations for Flood exposure.

    Retrieves narrative chunks using hybrid keyword + vector search.
    """
    vector = get_embedding(question)

    vector_query = VectorizedQuery(
        vector=vector,
        k_nearest_neighbors=top,
        fields="content_vector",
    )

    coverage = extract_coverage(question)
    search_text = question

    if coverage:
        search_text = f"{question} {coverage}"

    results = search_client.search(
        search_text=search_text,
        vector_queries=[vector_query],
        filter="record_type eq 'narrative'",
        top=top,
        select=[
            "source_file",
            "page_number",
            "chapter_number",
            "chapter_title",
            "section_heading",
            "record_type",
            "exposure_type",
            "content",
        ],
    )

    return [dict(result) for result in results]

def synthesize_answer(question: str, retrieved_records: List[Dict[str, Any]]) -> str:
    """
    Uses the chat model to answer only from retrieved records.

    Strict rule:
    Do not infer or invent values not present in retrieved records.
    """
    if not retrieved_records:
        return (
            "No matching records were retrieved. "
            "I cannot answer this from the indexed document without retrieved evidence."
        )

    evidence_blocks = []

    for i, record in enumerate(retrieved_records, start=1):
        evidence_blocks.append(
            f"[Source {i}]\n"
            f"record_type: {record.get('record_type')}\n"
            f"source_file: {record.get('source_file')}\n"
            f"page_number: {record.get('page_number')}\n"
            f"chapter_number: {record.get('chapter_number')}\n"
            f"chapter_title: {record.get('chapter_title')}\n"
            f"section_heading: {record.get('section_heading')}\n"
            f"exposure_type: {record.get('exposure_type')}\n"
            f"coverage_type: {record.get('coverage_type')}\n"
            f"limit_amount_text: {record.get('limit_amount_text')}\n"
            f"limit_amount_number: {record.get('limit_amount_number')}\n"
            f"deductible_amount_text: {record.get('deductible_amount_text')}\n"
            f"deductible_amount_number: {record.get('deductible_amount_number')}\n"
            f"content: {record.get('content')}\n"
        )

    evidence = "\n\n".join(evidence_blocks)

    response = openai_client.chat.completions.create(
        model=AZURE_OPENAI_CHAT_DEPLOYMENT,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer insurance underwriting policy questions using only the retrieved evidence. "
                    "Do not infer, estimate, calculate, or invent values that are not explicitly present in the evidence. "
                    "If multiple rows match, list all rows. "
                    "If the evidence does not contain the requested value, say it is not present in the retrieved evidence. "
                    "Always include source file, page number, and chapter number when available. "
                    "For comparisons, compare only the retrieved rows."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Retrieved evidence:\n{evidence}"
                ),
            },
        ],
        temperature=0,
    )

    return response.choices[0].message.content

def format_compare_coverage_answer(
    question: str,
    rows: List[Dict[str, Any]],
    policy_numbers: List[int],
    coverage: str,
) -> str:
    """
    Deterministic answer for:
    Compare Fire deductibles across policies 1, 5, and 6.

    This avoids asking the LLM to interpret structured rows.
    It lists every retrieved row and explicitly notes missing policies.
    """
    lines = []

    lines.append(f"Comparison for coverage type: {coverage}")
    lines.append("")
    lines.append("I only use retrieved table rows. I do not infer missing values.")
    lines.append("")

    rows_by_policy: Dict[int, List[Dict[str, Any]]] = {}

    for row in rows:
        chapter_number = row.get("chapter_number")

        if chapter_number is None:
            continue

        chapter_number = int(chapter_number)

        if chapter_number not in rows_by_policy:
            rows_by_policy[chapter_number] = []

        rows_by_policy[chapter_number].append(row)

    for policy_number in policy_numbers:
        policy_rows = rows_by_policy.get(policy_number, [])

        lines.append(f"Policy {policy_number}:")

        if not policy_rows:
            lines.append(
                f"- No retrieved {coverage} table rows were found for policy {policy_number}."
            )
            lines.append("")
            continue

        for index, row in enumerate(policy_rows, start=1):
            lines.append(
                f"- Row {index}: "
                f"Deductible {row.get('deductible_amount_text')} "
                f"| Limit {row.get('limit_amount_text')} "
                f"| Page {row.get('page_number')} "
                f"| Source file {row.get('source_file')}"
            )

        lines.append("")

    return "\n".join(lines)

def classify_question(question: str) -> str:
    q = question.lower()

    if "largest limit" in q or "highest limit" in q or "maximum limit" in q:
        return "largest_limit"

    if "compare" in q and "deductible" in q:
        return "compare_coverage"

    if "list all" in q and "rows" in q:
        return "coverage_in_policy"

    if "limit" in q and "deductible" in q:
        return "coverage_in_policy"

    if "summarize" in q or "underwriting considerations" in q:
        return "narrative_summary"

    return "narrative_summary"


def answer_question(question: str) -> None:
    question_type = classify_question(question)
    policy_numbers = extract_policy_numbers(question)
    coverage = extract_coverage(question)

    print(f"\nQuestion type: {question_type}")
    print(f"Detected policies: {policy_numbers}")
    print(f"Detected coverage: {coverage}")

    if question_type == "coverage_in_policy":
        if not policy_numbers or not coverage:
            print("I need a policy number and coverage type for this question.")
            return

        rows = search_coverage_in_policy(policy_numbers[0], coverage)
        print_retrieved_records(rows)
        print("\nSynthesized answer:")
        print(synthesize_answer(question, rows))
        return

    if question_type == "compare_coverage":
        if not policy_numbers or not coverage:
            print("I need policy numbers and a coverage type for this comparison.")
            return

        rows = search_coverage_across_policies(policy_numbers, coverage)
        print_retrieved_records(rows)

        print("\nDeterministic comparison answer:")
        print(
            format_compare_coverage_answer(
                question=question,
                rows=rows,
                policy_numbers=policy_numbers,
                coverage=coverage,
            )
        )
        return

    if question_type == "largest_limit":
        if not policy_numbers:
            print("I need a policy number for largest-limit questions.")
            return

        rows = search_largest_limit_in_policy(policy_numbers[0])
        print_retrieved_records(rows)
        print("\nSynthesized answer:")
        print(synthesize_answer(question, rows))
        return

    rows = hybrid_search_narrative(question)
    print_retrieved_records(rows)
    print("\nSynthesized answer:")
    print(synthesize_answer(question, rows))


def main():
    print("Insurance Policy RAG Query Tool")
    print("Type a question, or type 'exit' to quit.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        answer_question(question)


if __name__ == "__main__":
    main()