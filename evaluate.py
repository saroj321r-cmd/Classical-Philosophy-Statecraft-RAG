"""Run the five assessment questions and print machine-readable results."""
import json
from rag_pipeline import answer

QUESTIONS = {
    "Q1": "According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?",
    "Q2": "In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?",
    "Q3": "How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?",
    "Q4": "What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?",
    "Q5": "Which political coalition won the 2024 Indian General Election?",
}

if __name__ == "__main__":
    results = {}
    for key, question in QUESTIONS.items():
        results[key] = {"question": question, **answer(question)}
    print(json.dumps(results, ensure_ascii=False, indent=2))
