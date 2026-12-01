from __future__ import annotations

from .schema import Document, QueryExample


def load_mock_examples() -> list[QueryExample]:
    rows = [
        ("q1", "Who founded Microsoft and where was it founded?", "Bill Gates and Paul Allen", [
            ("Microsoft", ["Microsoft was founded by Bill Gates and Paul Allen in 1975."]),
            ("Albuquerque", ["Microsoft was founded in Albuquerque, New Mexico before moving to Washington."]),
            ("Apple Inc.", ["Apple was founded by Steve Jobs, Steve Wozniak and Ronald Wayne."]),
            ("New Mexico", ["Albuquerque is the largest city in New Mexico."]),
        ], [("Microsoft", 0), ("Albuquerque", 0)]),
        ("q2", "Which country is the Eiffel Tower located in and who designed it?", "France and Gustave Eiffel", [
            ("Eiffel Tower", ["The Eiffel Tower is an iron lattice tower in Paris, France.", "It was designed by Gustave Eiffel's engineering company."]),
            ("Gustave Eiffel", ["Gustave Eiffel was a French civil engineer and entrepreneur."]),
            ("Paris", ["Paris is the capital and largest city of France."]),
            ("London", ["London is the capital of the United Kingdom."]),
        ], [("Eiffel Tower", 0), ("Eiffel Tower", 1)]),
        ("q3", "What planet is known as the Red Planet and how many moons does it have?", "Mars and two moons", [
            ("Mars", ["Mars is often called the Red Planet.", "Mars has two small moons, Phobos and Deimos."]),
            ("Phobos", ["Phobos is one of the two moons of Mars."]),
            ("Jupiter", ["Jupiter is the largest planet in the Solar System."]),
            ("Deimos", ["Deimos is the smaller outer moon of Mars."]),
        ], [("Mars", 0), ("Mars", 1)]),
        ("q4", "What is Python used for and who created it?", "software development and Guido van Rossum", [
            ("Python", ["Python is a high-level programming language used for software development, data analysis and automation."]),
            ("Guido van Rossum", ["Guido van Rossum created Python and first released it in 1991."]),
            ("Programming language", ["A programming language is a formal language used to communicate instructions to a computer."]),
            ("Java", ["Java is a general-purpose programming language."]),
        ], [("Python", 0), ("Guido van Rossum", 0)]),
        ("q5", "Who developed the theory of relativity and what field was he known for?", "Albert Einstein and physics", [
            ("Albert Einstein", ["Albert Einstein developed the theories of special and general relativity.", "He was a physicist known for major contributions to theoretical physics."]),
            ("Relativity", ["Relativity is a theory of physics developed by Albert Einstein."]),
            ("Physics", ["Physics is the natural science studying matter, energy and their interactions."]),
            ("Isaac Newton", ["Isaac Newton was an English mathematician and physicist."]),
        ], [("Albert Einstein", 0), ("Albert Einstein", 1)]),
    ]
    out = []
    for qid, question, answer, docs, facts in rows:
        out.append(
            QueryExample(
                query_id=qid,
                question=question,
                answer=answer,
                documents=[Document(doc_id=f"{qid}_d{i}", title=t, sentences=s) for i, (t, s) in enumerate(docs)],
                supporting_facts=facts,
            )
        )
    return out
