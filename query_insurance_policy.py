import os
import re
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import OpenAI


# ============================================================
# Load environment variables
# ============================================================

load_dotenv()

AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_ADMIN_KEY = os.getenv("AZURE_SEARCH_ADMIN_KEY")
AZURE_SEARCH_INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME")

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
AZURE_OPENAI_CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-oss-120b")


# ============================================================
# Clients
# ============================================================

search_client = SearchClient(
    endpoint=AZURE_SEARCH_ENDPOINT,
    index_name=AZURE_SEARCH_INDEX_NAME,
    credential=AzureKeyCredential(AZURE_SEARCH_ADMIN_KEY),
)

openai_client = OpenAI(
    base_url=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
)


# ============================================================
# Constants
# ============================================================

KNOWN_COVERAGES = [
    "Fire",
    "Flood",
    "Cyber",
    "Liability",
    "Earthquake",
    "Windstorm",
]

TABLE_SELECT_FIELDS = [
    "source_file",
    "page_number",
    "chapter_number",
    "policy_number",
    "chapter_title",
    "section_heading",
    "record_type",
    "exposure_type",
    "coverage_type",
    "coverage_type_normalized",
    "limit_amount_text",
    "limit_amount_number",
    "deductible_amount_text",
    "deductible_amount_number",
    "row_index",
    "answer_priority",
    "content",
]

NARRATIVE_SELECT_FIELDS = [
    "source_file",
    "page_number",
    "chapter_number",
    "policy_number",
    "chapter_title",
    "section_heading",
    "record_type",
    "exposure_type",
    "answer_priority",
    "content",
]


# ============================================================
# General helper functions
# ============================================================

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


def normalize_coverage_type(value: Optional[str]) -> str:
    """
    Normalizes coverage values to match v2 coverage_type_normalized.

    Examples:
    Fire -> fire
    Flood -> flood
    Limits & Deductibles -> limits_deductibles
    """
    if value is None:
        return ""

    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def build_policy_number_or_filter(policy_numbers: List[int]) -> str:
    """
    Builds numeric OR filter for policy_number.

    Example:
    [1, 5, 6] -> "(policy_number eq 1 or policy_number eq 5 or policy_number eq 6)"
    """
    if not policy_numbers:
        return ""

    parts = [f"policy_number eq {int(policy_number)}" for policy_number in policy_numbers]
    return "(" + " or ".join(parts) + ")"


def build_chapter_number_or_filter(policy_numbers: List[int]) -> str:
    """
    Legacy fallback filter for chapter_number.

    The v2 path should use policy_number, but keeping this helper makes it easier
    to debug if you temporarily point back to the v1 index.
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
    numbers: List[int] = []

    matches = re.findall(
        r"\b(?:policy|policies|chapter|chapters)\s+([0-9,\sand]+)",
        question,
        flags=re.IGNORECASE,
    )

    for match in matches:
        for num in re.findall(r"\d+", match):
            numbers.append(int(num))

    deduped: List[int] = []
    for number in numbers:
        if number not in deduped:
            deduped.append(number)

    return deduped


def extract_coverage(question: str) -> Optional[str]:
    for coverage in KNOWN_COVERAGES:
        if re.search(rf"\b{re.escape(coverage)}\b", question, re.IGNORECASE):
            return coverage
    return None


def safe_text(value: Any) -> str:
    """
    Return printable text without inventing missing values.
    """
    if value is None:
        return "not present in retrieved row"

    text = str(value).strip()
    if not text:
        return "not present in retrieved row"

    return text


def get_policy_number_from_row(row: Dict[str, Any]) -> Optional[int]:
    """
    Prefer v2 policy_number. Fall back to chapter_number for debugging output.
    """
    value = row.get("policy_number")
    if value is None:
        value = row.get("chapter_number")

    if value is None:
        return None

    return int(value)


def print_retrieved_records(records: List[Dict[str, Any]]) -> None:
    """
    Prints retrieved records in a readable debug format.

    This is diagnostic output. Final table-style answers are produced by the
    deterministic formatter functions below.
    """
    if not records:
        print("No matching records were retrieved.")
        print("I will not infer values that were not present in retrieved records.")
        return

    for i, record in enumerate(records, start=1):
        record_type = record.get("record_type", "")

        print(f"\nResult {i}")
        print(f"Record type: {record_type}")
        print(f"Policy number: {record.get('policy_number')}")
        print(f"Chapter number: {record.get('chapter_number')}")
        print(f"Answer priority: {record.get('answer_priority')}")
        print(f"Page: {record.get('page_number')}")
        print(f"Section: {record.get('section_heading')}")
        print(f"Source file: {record.get('source_file')}")

        if record_type == "table_row":
            print(f"Coverage: {record.get('coverage_type')}")
            print(f"Coverage normalized: {record.get('coverage_type_normalized')}")
            print(f"Limit: {record.get('limit_amount_text')}")
            print(f"Deductible: {record.get('deductible_amount_text')}")

        if record.get("exposure_type"):
            print(f"Exposure: {record.get('exposure_type')}")

        print(f"Content: {record.get('content')}")


# ============================================================
# Azure AI Search retrieval functions — v2 fields
# ============================================================

def search_coverage_in_policy(
    policy_number: int,
    coverage: str,
    top: int = 50,
) -> List[Dict[str, Any]]:
    """
    Handles deterministic table-row questions such as:
    - What are the Flood limits and deductibles for policy 6?
    - List all Cyber coverage rows in policy 3.

    v2 exact filter uses:
    - policy_number
    - coverage_type_normalized
    - answer_priority eq 100
    """
    coverage_normalized = odata_escape_string(normalize_coverage_type(coverage))

    filter_expr = (
        f"record_type eq 'table_row' "
        f"and answer_priority eq 100 "
        f"and policy_number eq {int(policy_number)} "
        f"and coverage_type_normalized eq '{coverage_normalized}'"
    )

    print("DEBUG Azure Search coverage-in-policy v2 filter:")
    print(filter_expr)

    results = search_client.search(
        search_text="*",
        filter=filter_expr,
        top=top,
        select=TABLE_SELECT_FIELDS,
        order_by=["page_number asc", "row_index asc"],
    )

    return [dict(result) for result in results]


def search_coverage_across_policies(
    policy_numbers: List[int],
    coverage: str,
    top: int = 100,
) -> List[Dict[str, Any]]:
    """
    Handles deterministic comparison questions such as:
    - Compare Fire deductibles across policies 1, 5, and 6.

    v2 exact filter uses:
    - policy_number numeric OR
    - coverage_type_normalized
    - answer_priority eq 100
    """
    if not policy_numbers:
        return []

    coverage_normalized = odata_escape_string(normalize_coverage_type(coverage))
    policy_filter = build_policy_number_or_filter(policy_numbers)

    exact_filter = (
        f"record_type eq 'table_row' "
        f"and answer_priority eq 100 "
        f"and {policy_filter} "
        f"and coverage_type_normalized eq '{coverage_normalized}'"
    )

    print("DEBUG Azure Search exact compare v2 filter:")
    print(exact_filter)

    exact_results = search_client.search(
        search_text="*",
        filter=exact_filter,
        top=top,
        select=TABLE_SELECT_FIELDS,
        order_by=["policy_number asc", "page_number asc", "row_index asc"],
    )

    rows = [dict(result) for result in exact_results]
    if rows:
        return rows

    print("No exact coverage_type_normalized matches found. Trying broader v2 compare search...")

    fallback_filter = (
        f"record_type eq 'table_row' "
        f"and answer_priority eq 100 "
        f"and {policy_filter}"
    )

    print("DEBUG Azure Search fallback compare v2 filter:")
    print(fallback_filter)

    fallback_results = search_client.search(
        search_text=coverage,
        filter=fallback_filter,
        top=top,
        select=TABLE_SELECT_FIELDS,
        order_by=["policy_number asc", "page_number asc", "row_index asc"],
    )

    return [dict(result) for result in fallback_results]


def search_largest_limit_in_policy(
    policy_number: int,
    top: int = 5,
) -> List[Dict[str, Any]]:
    """
    Handles deterministic largest-limit questions such as:
    - Which coverage type has the largest limit in policy 6?

    Azure AI Search sorts by limit_amount_number desc. The deterministic
    formatter treats the first retrieved row as the largest retrieved limit.
    """
    filter_expr = (
        f"record_type eq 'table_row' "
        f"and answer_priority eq 100 "
        f"and policy_number eq {int(policy_number)} "
        f"and limit_amount_number ne null"
    )

    print("DEBUG Azure Search largest-limit v2 filter:")
    print(filter_expr)

    results = search_client.search(
        search_text="*",
        filter=filter_expr,
        top=top,
        select=TABLE_SELECT_FIELDS,
        order_by=["limit_amount_number desc"],
    )

    return [dict(result) for result in results]


def hybrid_search_narrative(question: str, top: int = 8) -> List[Dict[str, Any]]:
    """
    Handles narrative questions such as:
    - Summarize underwriting considerations for Flood exposure.

    This is the only retrieval path intended to feed LLM answer synthesis.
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

    filter_expr = "record_type eq 'narrative' and answer_priority eq 10"

    print("DEBUG Azure Search narrative v2 filter:")
    print(filter_expr)

    results = search_client.search(
        search_text=search_text,
        vector_queries=[vector_query],
        filter=filter_expr,
        top=top,
        select=NARRATIVE_SELECT_FIELDS,
    )

    return [dict(result) for result in results]


# ============================================================
# LLM synthesis — narrative answers only
# ============================================================

def synthesize_answer(question: str, retrieved_records: List[Dict[str, Any]]) -> str:
    """
    Uses the chat model to answer only from retrieved narrative records.

    Step 11/15.2 rule:
    Table-style answers must not call this function. Only narrative_summary
    calls this function.
    """
    if not retrieved_records:
        return (
            "No matching narrative records were retrieved. "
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
            f"policy_number: {record.get('policy_number')}\n"
            f"chapter_title: {record.get('chapter_title')}\n"
            f"section_heading: {record.get('section_heading')}\n"
            f"exposure_type: {record.get('exposure_type')}\n"
            f"answer_priority: {record.get('answer_priority')}\n"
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
                    "If the evidence does not contain the requested value, say it is not present in the retrieved evidence. "
                    "Always include source file, page number, and policy/chapter number when available."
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


# ============================================================
# Deterministic table answer formatters
# ============================================================

def format_coverage_in_policy_answer(
    rows: List[Dict[str, Any]],
    policy_number: int,
    coverage: str,
) -> str:
    """
    Deterministic answer for one coverage in one policy.

    Used for questions like:
    - What are the Flood limits and deductibles for policy 6?
    - List all Cyber coverage rows in policy 3.
    """
    lines: List[str] = []

    lines.append(f"Coverage rows for {coverage} in policy {policy_number}")
    lines.append("")
    lines.append("I only use retrieved table rows. I do not infer missing values.")
    lines.append("")

    if not rows:
        lines.append(
            f"No retrieved {coverage} table rows were found for policy {policy_number}."
        )
        return "\n".join(lines)

    for index, row in enumerate(rows, start=1):
        lines.append(
            f"- Row {index}: "
            f"Limit {safe_text(row.get('limit_amount_text'))} "
            f"| Deductible {safe_text(row.get('deductible_amount_text'))} "
            f"| Page {safe_text(row.get('page_number'))} "
            f"| Source file {safe_text(row.get('source_file'))}"
        )

    return "\n".join(lines)


def format_largest_limit_answer(
    rows: List[Dict[str, Any]],
    policy_number: int,
) -> str:
    """
    Deterministic answer for largest retrieved limit in one policy.

    Assumption:
    search_largest_limit_in_policy() already sorted by limit_amount_number desc.
    Therefore rows[0] is the largest retrieved limit.
    """
    lines: List[str] = []

    lines.append(f"Largest retrieved limit for policy {policy_number}")
    lines.append("")
    lines.append("I only use retrieved table rows sorted by limit_amount_number desc. I do not infer missing values.")
    lines.append("")

    if not rows:
        lines.append(
            f"No retrieved table rows with a numeric limit were found for policy {policy_number}."
        )
        return "\n".join(lines)

    top_row = rows[0]

    lines.append("Largest retrieved row:")
    lines.append(
        f"- Coverage {safe_text(top_row.get('coverage_type'))} "
        f"| Limit {safe_text(top_row.get('limit_amount_text'))} "
        f"| Deductible {safe_text(top_row.get('deductible_amount_text'))} "
        f"| Page {safe_text(top_row.get('page_number'))} "
        f"| Source file {safe_text(top_row.get('source_file'))}"
    )

    if len(rows) > 1:
        lines.append("")
        lines.append("Other high-limit rows retrieved:")

        for index, row in enumerate(rows[1:], start=2):
            lines.append(
                f"- Row {index}: "
                f"Coverage {safe_text(row.get('coverage_type'))} "
                f"| Limit {safe_text(row.get('limit_amount_text'))} "
                f"| Deductible {safe_text(row.get('deductible_amount_text'))} "
                f"| Page {safe_text(row.get('page_number'))} "
                f"| Source file {safe_text(row.get('source_file'))}"
            )

    return "\n".join(lines)


def format_compare_coverage_answer(
    question: str,
    rows: List[Dict[str, Any]],
    policy_numbers: List[int],
    coverage: str,
) -> str:
    """
    Deterministic answer for comparing a coverage across policies.

    Used for questions like:
    - Compare Fire deductibles across policies 1, 5, and 6.

    This avoids asking the LLM to interpret structured rows.
    It lists every retrieved row and explicitly notes missing policies.
    """
    lines: List[str] = []

    lines.append(f"Comparison for coverage type: {coverage}")
    lines.append("")
    lines.append("I only use retrieved table rows. I do not infer missing values.")
    lines.append("")

    rows_by_policy: Dict[int, List[Dict[str, Any]]] = {}

    for row in rows:
        row_policy_number = get_policy_number_from_row(row)

        if row_policy_number is None:
            continue

        if row_policy_number not in rows_by_policy:
            rows_by_policy[row_policy_number] = []

        rows_by_policy[row_policy_number].append(row)

    for requested_policy_number in policy_numbers:
        policy_rows = rows_by_policy.get(requested_policy_number, [])

        lines.append(f"Policy {requested_policy_number}:")

        if not policy_rows:
            lines.append(
                f"- No retrieved {coverage} table rows were found for policy {requested_policy_number}."
            )
            lines.append("")
            continue

        for index, row in enumerate(policy_rows, start=1):
            lines.append(
                f"- Row {index}: "
                f"Deductible {safe_text(row.get('deductible_amount_text'))} "
                f"| Limit {safe_text(row.get('limit_amount_text'))} "
                f"| Page {safe_text(row.get('page_number'))} "
                f"| Source file {safe_text(row.get('source_file'))}"
            )

        lines.append("")

    return "\n".join(lines)


# ============================================================
# Classification and orchestration
# ============================================================

def classify_question(question: str) -> str:
    """
    Route exact table-style questions away from the LLM.

    Rules:
    - largest/highest/maximum/biggest limit -> largest_limit
    - compare + deductible/limit -> compare_coverage
    - list all/show all -> coverage_in_policy
    - limit + deductible -> coverage_in_policy
    - deductible + coverage + policy number -> coverage_in_policy
    - summarize/underwriting considerations/explain -> narrative_summary
    """
    q = question.lower()
    policy_numbers = extract_policy_numbers(question)
    coverage = extract_coverage(question)

    has_policy = len(policy_numbers) > 0
    has_coverage = coverage is not None
    mentions_limit = "limit" in q or "limits" in q
    mentions_deductible = "deductible" in q or "deductibles" in q

    largest_words = ["largest", "highest", "maximum", "biggest"]
    if any(word in q for word in largest_words) and mentions_limit and has_policy:
        return "largest_limit"

    if "compare" in q and (mentions_deductible or mentions_limit):
        return "compare_coverage"

    list_all_phrases = ["list all", "show all", "all coverage rows", "coverage rows"]
    if any(phrase in q for phrase in list_all_phrases) and has_policy and has_coverage:
        return "coverage_in_policy"

    if mentions_limit and mentions_deductible and has_policy and has_coverage:
        return "coverage_in_policy"

    if mentions_deductible and has_policy and has_coverage:
        return "coverage_in_policy"

    if "summarize" in q or "underwriting considerations" in q or "explain" in q:
        return "narrative_summary"

    return "narrative_summary"


def answer_question(question: str) -> str:
    """
    Answer a question and return the final answer string.

    This function also prints debug information for command-line use.
    """
    question_type = classify_question(question)
    policy_numbers = extract_policy_numbers(question)
    coverage = extract_coverage(question)

    print(f"\nQuestion type: {question_type}")
    print(f"Detected policies: {policy_numbers}")
    print(f"Detected coverage: {coverage}")

    if question_type == "coverage_in_policy":
        if not policy_numbers or not coverage:
            answer = "I need a policy number and coverage type for this table question."
            print(answer)
            return answer

        rows = search_coverage_in_policy(policy_numbers[0], coverage)
        print_retrieved_records(rows)

        answer = format_coverage_in_policy_answer(
            rows=rows,
            policy_number=policy_numbers[0],
            coverage=coverage,
        )

        print("\nDeterministic answer:")
        print(answer)
        return answer

    if question_type == "compare_coverage":
        if not policy_numbers or not coverage:
            answer = "I need policy numbers and a coverage type for this comparison."
            print(answer)
            return answer

        rows = search_coverage_across_policies(policy_numbers, coverage)
        print_retrieved_records(rows)

        answer = format_compare_coverage_answer(
            question=question,
            rows=rows,
            policy_numbers=policy_numbers,
            coverage=coverage,
        )

        print("\nDeterministic comparison answer:")
        print(answer)
        return answer

    if question_type == "largest_limit":
        if not policy_numbers:
            answer = "I need a policy number for largest-limit questions."
            print(answer)
            return answer

        rows = search_largest_limit_in_policy(policy_numbers[0])
        print_retrieved_records(rows)

        answer = format_largest_limit_answer(
            rows=rows,
            policy_number=policy_numbers[0],
        )

        print("\nDeterministic answer:")
        print(answer)
        return answer

    # Narrative summary is the only branch that calls the LLM.
    rows = hybrid_search_narrative(question)
    print_retrieved_records(rows)

    answer = synthesize_answer(question, rows)

    print("\nLLM synthesized narrative answer:")
    print(answer)
    return answer


def main() -> None:
    print("Insurance Policy RAG Query Tool — v2")
    print("Type a question, or type 'exit' to quit.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        answer_question(question)


if __name__ == "__main__":
    main()
