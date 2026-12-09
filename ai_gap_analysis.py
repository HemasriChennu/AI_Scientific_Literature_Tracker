
import re
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "llama3.2"


def extract_relevant_passages(text, limit=5):
    text = re.sub(r"\s+", " ", text)

    keywords = [
        "limitation", "limitations", "future work",
        "future research", "further research",
        "research gap", "lack of", "not addressed",
        "not considered", "challenge", "challenges",
        "open problem", "underexplored", "however",
        "we leave"
    ]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    matches = []
    seen = set()

    for sentence in sentences:
        sentence = sentence.strip()

        if len(sentence.split()) < 8:
            continue

        lower = sentence.lower()

        if any(keyword in lower for keyword in keywords):
            normalized = re.sub(r"\W+", "", lower)

            if normalized not in seen:
                seen.add(normalized)
                matches.append(sentence[:700])

        if len(matches) >= limit:
            break

    if not matches:
        matches = [
            sentence.strip()[:700]
            for sentence in sentences
            if len(sentence.split()) >= 12
        ][:2]

    return matches


def analyze_research_gaps(papers, model=DEFAULT_MODEL):

    if not papers:
        raise ValueError("Please select at least one research paper.")

    paper_sections = []

    for filename, paper in papers.items():
        text = paper.get("text", "")

        if not text.strip():
            continue

        passages = extract_relevant_passages(text)

        excerpt_text = "\n".join(
            f"- {passage}" for passage in passages
        )

        paper_sections.append(
            f"PAPER: {filename}\n"
            f"EXTRACTED PASSAGES:\n{excerpt_text}"
        )

    if not paper_sections:
        raise ValueError("No readable text was found in the papers.")

    prompt = f"""
You are an assistant for scientific literature analysis.

Analyze these research paper excerpts.

Use these headings:
A. Research problem overview
B. Comparison of the papers
C. Limitations explicitly stated by authors
D. Future work explicitly mentioned
E. Candidate research questions
F. Supporting evidence and source paper
G. Additional literature review needed

Separate author-reported limitations from your own hypotheses.
For every candidate question, identify its supporting paper
and excerpt.
Do not invent quotations, results, or paper details.
Do not claim that a gap is novel or confirmed without checking
additional recent literature.
If evidence is insufficient, say so.

PAPER EXCERPTS:
{chr(10).join(paper_sections)}
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 1200
                }
            },
            timeout=300
        )

        response.raise_for_status()

        result = response.json()
        answer = result.get("message", {}).get("content", "")

        if not answer:
            raise RuntimeError("Ollama returned an empty answer.")

        return answer

    except requests.exceptions.ConnectionError as error:
        raise RuntimeError(
            "Cannot connect to Ollama. Make sure Ollama is installed "
            "and running on your computer."
        ) from error

    except requests.exceptions.Timeout as error:
        raise RuntimeError(
            "Ollama took too long to respond. Try fewer papers."
        ) from error

    except requests.exceptions.HTTPError as error:
        raise RuntimeError(
            f"Ollama returned an HTTP error: {error}. "
            "Check that the model is installed using ollama list."
        ) from error
