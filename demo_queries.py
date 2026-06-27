from query_insurance_policy import answer_question


DEMO_QUESTIONS = [
    "What are the Flood limits and deductibles for policy 10?",
    #"List all Cyber coverage rows in policy 25.",
    #"Compare Fire deductibles across policies 1, 5, and 10.",
    #"Which coverage type has the largest limit in policy 100?",
    "Summarize underwriting considerations for Flood exposure.",
]


def main() -> None:
    print("Insurance RAG Demo")
    print("=" * 80)

    for index, question in enumerate(DEMO_QUESTIONS, start=1):
        print("\n" + "=" * 80)
        print(f"Demo question {index}: {question}")
        print("=" * 80)
        answer_question(question)


if __name__ == "__main__":
    main()