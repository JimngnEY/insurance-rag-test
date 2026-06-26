from query_insurance_policy import answer_question


TRIAL_TEST_QUESTIONS = [
    "What are the Flood limits and deductibles for policy 6?",
    "List all Cyber coverage rows in policy 3.",
    "Compare Fire deductibles across policies 1, 5, and 6.",
    "Which coverage type has the largest limit in policy 6?",
    "Summarize underwriting considerations for Flood exposure.",
]


FULL_DOCUMENT_TEST_QUESTIONS = [
    "What are the Flood limits and deductibles for policy 10?",
    "List all Cyber coverage rows in policy 25.",
    "Compare Fire deductibles across policies 1, 5, and 10.",
    "Which coverage type has the largest limit in policy 100?",
    "Summarize underwriting considerations for Flood exposure.",
]


def run_questions(label: str, questions: list[str]) -> None:
    print("\n" + "#" * 80)
    print(label)
    print("#" * 80)

    for index, question in enumerate(questions, start=1):
        print("\n" + "=" * 80)
        print(f"TEST {index}: {question}")
        print("=" * 80)
        answer_question(question)


def main() -> None:
    run_questions("TRIAL REGRESSION TESTS", TRIAL_TEST_QUESTIONS)
    run_questions("FULL DOCUMENT TESTS", FULL_DOCUMENT_TEST_QUESTIONS)


if __name__ == "__main__":
    main()