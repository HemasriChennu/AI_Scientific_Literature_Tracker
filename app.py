
import re
from collections import Counter

import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from knowledge_graph import (
    build_knowledge_graph,
    save_knowledge_graph,
)

from ai_gap_analysis import analyze_research_gaps


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Scientific Literature Tracker",
    page_icon="📚",
    layout="wide",
)

st.title("📚 AI Scientific Literature Evolution and Research Gap Tracker")

st.caption(
    "An intelligent platform for analyzing scientific papers, "
    "identifying research directions, comparing studies, "
    "and visualizing research connections."
)


# ============================================================
# 2. SESSION STATE
# ============================================================

if "papers" not in st.session_state:
    st.session_state.papers = {}

if "ai_gap_report" not in st.session_state:
    st.session_state.ai_gap_report = ""

if "ai_gap_papers" not in st.session_state:
    st.session_state.ai_gap_papers = []


# ============================================================
# 3. PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)

    pages = []

    for page in reader.pages:
        pages.append(page.extract_text() or "")

    return "\n".join(pages)


# ============================================================
# 4. SENTENCE PROCESSING
# ============================================================

def split_sentences(text):
    text = re.sub(r"\s+", " ", text.strip())

    if not text:
        return []

    return re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        text,
    )


def find_sentences(text, keywords):
    results = []

    for sentence in split_sentences(text):

        lower_sentence = sentence.lower()

        if any(keyword in lower_sentence for keyword in keywords):

            if len(sentence.split()) >= 6:
                results.append(sentence.strip())

    return list(dict.fromkeys(results))


# ============================================================
# 5. AUTOMATIC PAPER SUMMARY
# ============================================================

def create_summary(text, number=5):

    sentences = [
        sentence
        for sentence in split_sentences(text)
        if len(sentence.split()) >= 8
    ]

    if not sentences:
        return ["Not enough readable text to create a summary."]

    words = re.findall(
        r"\b[a-zA-Z]{3,}\b",
        text.lower(),
    )

    stop_words = set(ENGLISH_STOP_WORDS)

    frequencies = Counter(
        word
        for word in words
        if word not in stop_words
    )

    ranked_sentences = []

    for index, sentence in enumerate(sentences):

        sentence_words = re.findall(
            r"\b[a-zA-Z]{3,}\b",
            sentence.lower(),
        )

        score = sum(
            frequencies[word]
            for word in sentence_words
        )

        ranked_sentences.append(
            (index, score, sentence)
        )

    ranked_sentences.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    selected = sorted(
        ranked_sentences[:number],
        key=lambda item: item[0],
    )

    return [
        sentence
        for _, _, sentence in selected
    ]


# ============================================================
# 6. RESEARCH GAP CATEGORIES
# ============================================================

GAP_CATEGORIES = {

    "Knowledge Graph Construction and Representation": [
        "knowledge graph construction",
        "knowledge graph extraction",
        "knowledge graph",
        "flat representation",
        "scientific statements",
        "sparql endpoint",
    ],

    "Data Integration and Ontology Challenges": [
        "data integration",
        "ontology matching",
        "lack of standardization",
        "lack of standardisation",
        "heterogeneous data",
        "data interoperability",
        "diversely structured documents",
    ],

    "Entity Identity and Scholarly Search": [
        "author disambiguation",
        "entity disambiguation",
        "unique normalized identity",
        "unique normalised identity",
        "expert finding",
        "collaborator search",
        "author entity",
    ],

    "Limitations of Existing Work": [
        "limitation",
        "limitations",
        "shortcoming",
        "shortcomings",
        "drawback",
        "drawbacks",
        "not considered",
        "not addressed",
        "not captured",
        "challenge",
        "challenges",
        "constraint",
        "constraints",
    ],

    "Future Research Directions": [
        "future work",
        "future research",
        "further research",
        "future studies",
        "future direction",
        "remain to be explored",
        "open problem",
        "research gap",
        "underexplored",
        "unresolved",
    ],

    "Data and Evaluation Challenges": [
        "small dataset",
        "limited dataset",
        "lack of data",
        "data scarcity",
        "limited evaluation",
        "generalizability",
        "generalization",
        "generalisation",
        "scalability",
        "computational cost",
        "real-world",
        "real world",
    ],
}


# ============================================================
# 7. RESEARCH GAP DETECTION
# ============================================================

def detect_research_gaps(text):

    results = []
    seen = set()

    for sentence in split_sentences(text):

        sentence = sentence.strip()
        lower_sentence = sentence.lower()

        if len(sentence.split()) < 7:
            continue

        categories = []

        for category, keywords in GAP_CATEGORIES.items():

            if any(
                keyword in lower_sentence
                for keyword in keywords
            ):
                categories.append(category)

        if categories:

            normalized = re.sub(
                r"\W+",
                "",
                lower_sentence,
            )

            if normalized not in seen:

                seen.add(normalized)

                results.append({
                    "statement": sentence,
                    "categories": categories,
                })

    return results


# ============================================================
# 8. FUTURE RESEARCH SUGGESTIONS
# ============================================================

def suggest_direction(categories):

    suggestions = {

        "Knowledge Graph Construction and Representation": (
            "Explore improved knowledge graph representations "
            "that capture relationships, properties, and context "
            "from scientific papers."
        ),

        "Data Integration and Ontology Challenges": (
            "Investigate methods for integrating information "
            "from different scientific sources and aligning "
            "ontology concepts."
        ),

        "Entity Identity and Scholarly Search": (
            "Explore author entity resolution and disambiguation "
            "methods to improve researcher identification and "
            "collaborator search."
        ),

        "Limitations of Existing Work": (
            "Study the limitations reported by the authors "
            "and evaluate whether alternative methods can "
            "address them."
        ),

        "Future Research Directions": (
            "Examine the future research directions proposed "
            "by the authors and design experiments to investigate them."
        ),

        "Data and Evaluation Challenges": (
            "Evaluate suitable datasets and methods using "
            "clear performance metrics, robustness, and scalability."
        ),
    }

    return list(dict.fromkeys(
        suggestions[category]
        for category in categories
        if category in suggestions
    ))


# ============================================================
# 9. RESEARCH TREND ANALYSIS
# ============================================================

def calculate_trends(papers):

    topics = [
        "artificial intelligence",
        "machine learning",
        "deep learning",
        "large language model",
        "knowledge graph",
        "natural language processing",
        "research gap",
        "information extraction",
        "citation analysis",
        "neural network",
    ]

    rows = []

    for filename, paper in papers.items():

        text = paper["text"].lower()

        row = {
            "Paper": filename
        }

        for topic in topics:

            row[topic.title()] = len(
                re.findall(
                    re.escape(topic),
                    text,
                )
            )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 10. RESEARCH PAPER COMPARISON
# ============================================================

def build_comparison_table(papers):

    rows = []

    field_keywords = {

        "Objectives": [
            "objective",
            "aim of this study",
            "aim of this paper",
            "this paper proposes",
            "we propose",
            "this research aims",
            "the goal of this study",
        ],

        "Methods": [
            "methodology",
            "algorithm",
            "proposed method",
            "proposed approach",
            "framework",
            "model",
            "we use",
        ],

        "Datasets": [
            "dataset",
            "datasets",
            "benchmark",
            "corpus",
            "experimental data",
            "training data",
        ],

        "Technologies": [
            "python",
            "tensorflow",
            "pytorch",
            "bert",
            "transformer",
            "large language model",
            "knowledge graph",
            "scikit-learn",
        ],

        "Results": [
            "results show",
            "our results",
            "we found",
            "achieved",
            "outperforms",
            "demonstrate",
            "accuracy",
            "performance",
            "experimental results",
        ],
    }

    for filename, paper in papers.items():

        paper_text = paper.get("text", "")

        row = {
            "Research Paper": filename
        }

        for field, keywords in field_keywords.items():

            matches = find_sentences(
                paper_text,
                keywords,
            )

            row[field] = (
                " ".join(matches[:3])
                if matches
                else "Not detected"
            )

        rows.append(row)

    return pd.DataFrame(
        rows,
        columns=[
            "Research Paper",
            "Objectives",
            "Methods",
            "Datasets",
            "Technologies",
            "Results",
        ],
    )


# ============================================================
# 11. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📚 Project Navigation")

page = st.sidebar.radio(
    "Select a Module",
    [
        "Home",
        "Upload Research Papers",
        "Paper Summary",
        "Research Analysis",
        "Research Trends",
        "Research Gaps",
        "AI Research Gap Analysis",
        "Research Paper Comparison",
        "Knowledge Graph",
    ],
)


# ============================================================
# 12. HOME PAGE
# ============================================================

if page == "Home":

    st.subheader("Project Overview")

    st.write(
        """
        The AI Scientific Literature Evolution and Research Gap Tracker
        is designed to analyze scientific research papers using Natural
        Language Processing, Large Language Models, and Knowledge Graphs.
        """
    )

    st.write("### Main Project Features")

    st.markdown(
        """
        - Scientific paper PDF upload.
        - Automatic text extraction.
        - Research paper summarization.
        - Research methods and dataset analysis.
        - Research trend identification.
        - Candidate research gap detection.
        - AI-based research gap analysis using Ollama.
        - Research paper comparison.
        - Interactive knowledge graph visualization.
        """
    )

    st.metric(
        "Uploaded Research Papers",
        len(st.session_state.papers),
    )

    st.info(
        "Start by selecting 'Upload Research Papers' "
        "from the sidebar."
    )


# ============================================================
# 13. UPLOAD RESEARCH PAPERS
# ============================================================

elif page == "Upload Research Papers":

    st.subheader("Upload Scientific Research Papers")

    uploaded_files = st.file_uploader(
        "Upload PDF research papers",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:

        for uploaded_file in uploaded_files:

            if uploaded_file.name in st.session_state.papers:
                st.info(
                    f"{uploaded_file.name} is already uploaded."
                )
                continue

            try:

                with st.spinner(
                    f"Extracting text from {uploaded_file.name}..."
                ):

                    extracted_text = extract_pdf_text(
                        uploaded_file
                    )

                if not extracted_text.strip():

                    st.warning(
                        f"No readable text found in {uploaded_file.name}. "
                        "It may be a scanned PDF."
                    )
                    continue

                reader = PdfReader(uploaded_file)

                st.session_state.papers[uploaded_file.name] = {
                    "text": extracted_text,
                    "pages": len(reader.pages),
                }

                st.success(
                    f"Successfully uploaded: {uploaded_file.name}"
                )

            except Exception as error:

                st.error(
                    f"Error reading {uploaded_file.name}: {error}"
                )

    st.write("### Uploaded Papers")

    if st.session_state.papers:

        for filename, paper in st.session_state.papers.items():

            st.write(
                f"📄 **{filename}** | "
                f"Pages: {paper.get('pages', 'Unknown')} | "
                f"Characters: {len(paper['text'])}"
            )

    else:

        st.info("No research papers uploaded yet.")


# ============================================================
# 14. PAPER SUMMARY
# ============================================================

elif page == "Paper Summary":

    st.subheader("Automatic Research Paper Summary")

    if not st.session_state.papers:

        st.warning("Please upload research papers first.")

    else:

        selected_paper = st.selectbox(
            "Select a research paper",
            list(st.session_state.papers.keys()),
        )

        text = st.session_state.papers[
            selected_paper
        ]["text"]

        summary = create_summary(
            text,
            number=5,
        )

        st.write("### Summary")

        for index, sentence in enumerate(summary, 1):

            st.write(
                f"**{index}.** {sentence}"
            )

        st.download_button(
            "Download Summary",
            data="\n\n".join(summary),
            file_name="research_paper_summary.txt",
            mime="text/plain",
        )


# ============================================================
# 15. RESEARCH ANALYSIS
# ============================================================

elif page == "Research Analysis":

    st.subheader("Research Paper Analysis")

    if not st.session_state.papers:

        st.warning("Upload research papers first.")

    else:

        selected_paper = st.selectbox(
            "Select a paper",
            list(st.session_state.papers.keys()),
        )

        text = st.session_state.papers[
            selected_paper
        ]["text"]

        st.write("### Research Objectives")

        objectives = find_sentences(
            text,
            [
                "objective",
                "aim of this study",
                "aim of this paper",
                "this paper proposes",
                "we propose",
            ],
        )

        if objectives:

            for item in objectives[:8]:
                st.write(f"- {item}")

        else:
            st.info("No matching objective statements detected.")

        st.write("### Research Methods")

        methods = find_sentences(
            text,
            [
                "methodology",
                "algorithm",
                "proposed method",
                "proposed approach",
                "framework",
                "model",
                "we use",
            ],
        )

        if methods:

            for item in methods[:8]:
                st.write(f"- {item}")

        else:
            st.info("No matching method statements detected.")

        st.write("### Dataset Information")

        datasets = find_sentences(
            text,
            [
                "dataset",
                "datasets",
                "corpus",
                "benchmark",
                "training data",
                "experimental data",
            ],
        )

        if datasets:

            for item in datasets[:8]:
                st.write(f"- {item}")

        else:
            st.info("No matching dataset statements detected.")

        st.write("### Research Findings")

        findings = find_sentences(
            text,
            [
                "results show",
                "our results",
                "we found",
                "achieved",
                "outperforms",
                "demonstrate",
                "accuracy",
                "performance",
            ],
        )

        if findings:

            for item in findings[:8]:
                st.write(f"- {item}")

        else:
            st.info("No matching result statements detected.")


# ============================================================
# 16. RESEARCH TRENDS
# ============================================================

elif page == "Research Trends":

    st.subheader("Research Trend Analysis")

    if not st.session_state.papers:

        st.warning("Upload research papers first.")

    else:

        trends = calculate_trends(
            st.session_state.papers
        )

        st.write("### Keyword Frequency Table")

        st.dataframe(
            trends,
            use_container_width=True,
        )

        topic_columns = [
            column
            for column in trends.columns
            if column != "Paper"
        ]

        chart_data = trends.set_index(
            "Paper"
        )[topic_columns]

        st.write("### Topic Frequency Chart")

        st.bar_chart(chart_data)

        st.caption(
            "Keyword frequency shows how often selected topics appear. "
            "It does not independently establish a research trend."
        )

        st.download_button(
            "Download Research Trends CSV",
            data=trends.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="research_trends.csv",
            mime="text/csv",
        )


# ============================================================
# 17. RESEARCH GAP DETECTION
# ============================================================

elif page == "Research Gaps":

    st.subheader("Research Gap Detection")

    st.write(
        "Identify candidate research gap statements "
        "from uploaded scientific papers."
    )

    st.info(
        "These are preliminary keyword-based findings. "
        "They must be verified against the original paper "
        "and related literature."
    )

    if not st.session_state.papers:

        st.warning("Upload research papers first.")

    else:

        all_gaps = []

        category_counts = Counter()
        category_papers = {}

        for filename, paper in st.session_state.papers.items():

            gaps = detect_research_gaps(
                paper["text"]
            )

            for gap in gaps:

                all_gaps.append({
                    "paper": filename,
                    "statement": gap["statement"],
                    "categories": gap["categories"],
                })

                for category in gap["categories"]:

                    category_counts[category] += 1

                    category_papers.setdefault(
                        category,
                        set(),
                    ).add(filename)

        col1, col2 = st.columns(2)

        col1.metric(
            "Candidate Statements",
            len(all_gaps),
        )

        col2.metric(
            "Categories Identified",
            len(category_counts),
        )

        if all_gaps:

            st.write("### Research Gap Categories")

            category_df = pd.DataFrame([
                {
                    "Category": category,
                    "Matching Statements": count,
                    "Number of Papers": len(
                        category_papers[category]
                    ),
                }
                for category, count
                in category_counts.most_common()
            ])

            st.dataframe(
                category_df,
                use_container_width=True,
            )

            st.bar_chart(
                category_df.set_index(
                    "Category"
                )["Matching Statements"]
            )

            st.write("### Extracted Research Gap Statements")

            for index, gap in enumerate(
                all_gaps,
                start=1,
            ):

                with st.expander(
                    f"{index}. {gap['paper']}"
                ):

                    st.write("**Source Paper:**")
                    st.write(gap["paper"])

                    st.write("**Extracted Statement:**")
                    st.write(gap["statement"])

                    st.write("**Detected Categories:**")

                    for category in gap["categories"]:
                        st.write(f"- {category}")

                    st.write("**Possible Future Directions:**")

                    for direction in suggest_direction(
                        gap["categories"]
                    ):
                        st.write(f"- {direction}")

            st.write("### Recurring Themes")

            recurring_rows = []

            for category, filenames in category_papers.items():

                if len(filenames) >= 2:

                    recurring_rows.append({
                        "Theme": category,
                        "Number of Papers": len(filenames),
                        "Papers": ", ".join(
                            sorted(filenames)
                        ),
                    })

            if recurring_rows:

                st.dataframe(
                    pd.DataFrame(recurring_rows),
                    use_container_width=True,
                )

            else:

                st.info(
                    "No category was found in multiple uploaded papers."
                )

            export_rows = []

            for gap in all_gaps:

                export_rows.append({
                    "Paper": gap["paper"],
                    "Statement": gap["statement"],
                    "Categories": "; ".join(
                        gap["categories"]
                    ),
                    "Future Direction": " ".join(
                        suggest_direction(
                            gap["categories"]
                        )
                    ),
                    "Status": (
                        "Candidate only - requires verification"
                    ),
                })

            export_df = pd.DataFrame(export_rows)

            st.download_button(
                "Download Research Gap Report",
                data=export_df.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="research_gap_report.csv",
                mime="text/csv",
            )

        else:

            st.warning(
                "No matching candidate statements were detected."
            )


# ============================================================
# 18. AI RESEARCH GAP ANALYSIS USING OLLAMA
# ============================================================

elif page == "AI Research Gap Analysis":

    st.subheader("AI-Based Research Gap Analysis")

    st.write(
        "Use a locally running Ollama language model to compare "
        "paper excerpts and suggest candidate research questions."
    )

    st.info(
        "AI-generated suggestions are not proof of research novelty. "
        "Check them against recent scientific literature."
    )

    if not st.session_state.papers:

        st.warning("Upload research papers first.")

    else:

        paper_names = list(
            st.session_state.papers.keys()
        )

        default_selection = paper_names[
            :min(2, len(paper_names))
        ]

        selected_names = st.multiselect(
            "Select papers for AI analysis",
            options=paper_names,
            default=default_selection,
        )

        model_name = st.text_input(
            "Ollama Model",
            value="llama3.2",
        ).strip()

        if len(selected_names) > 4:

            st.warning(
                "Select a maximum of 4 papers."
            )

        analyze_clicked = st.button(
            "Analyze Research Gaps with AI",
            type="primary",
            disabled=(
                not selected_names
                or len(selected_names) > 4
                or not model_name
            ),
        )

        if analyze_clicked:

            selected_papers = {
                name: st.session_state.papers[name]
                for name in selected_names
            }

            try:

                with st.spinner(
                    "Ollama is analyzing your research papers..."
                ):

                    report = analyze_research_gaps(
                        selected_papers,
                        model=model_name,
                    )

                st.session_state.ai_gap_report = report

                st.session_state.ai_gap_papers = (
                    selected_names
                )

                st.success(
                    "AI research analysis completed."
                )

            except Exception as error:

                st.error(
                    f"AI analysis failed: {error}"
                )

        if st.session_state.ai_gap_report:

            st.write("### AI Research Gap Report")

            st.markdown(
                st.session_state.ai_gap_report
            )

            st.download_button(
                "Download AI Research Gap Report",
                data=st.session_state.ai_gap_report,
                file_name="ai_research_gap_report.txt",
                mime="text/plain",
            )


# ============================================================
# 19. RESEARCH PAPER COMPARISON
# ============================================================

elif page == "Research Paper Comparison":

    st.subheader("Research Paper Comparison")

    st.write(
        "Compare objectives, methods, datasets, technologies, "
        "and findings across uploaded scientific papers."
    )

    if not st.session_state.papers:

        st.warning("Upload research papers first.")

    else:

        comparison_df = build_comparison_table(
            st.session_state.papers
        )

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Paper Comparison CSV",
            data=comparison_df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="research_paper_comparison.csv",
            mime="text/csv",
        )

        st.caption(
            "'Not detected' means the keyword extractor did not find "
            "a matching sentence. It does not prove that the paper "
            "does not discuss the topic."
        )


# ============================================================
# 20. KNOWLEDGE GRAPH
# ============================================================

elif page == "Knowledge Graph":

    st.subheader("Interactive Research Knowledge Graph")

    st.write(
        "Visualize relationships between uploaded papers "
        "and important scientific research topics."
    )

    if not st.session_state.papers:

        st.warning("Upload research papers first.")

    else:

        try:

            graph = build_knowledge_graph(
                st.session_state.papers
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Graph Nodes",
                graph.number_of_nodes(),
            )

            col2.metric(
                "Graph Connections",
                graph.number_of_edges(),
            )

            if graph.number_of_nodes() == 0:

                st.warning(
                    "No topics were detected in the uploaded papers."
                )

            else:

                html_file = save_knowledge_graph(
                    graph
                )

                with open(
                    html_file,
                    "r",
                    encoding="utf-8",
                ) as file:

                    html_content = file.read()

                st.components.v1.html(
                    html_content,
                    height=680,
                    scrolling=True,
                )

                st.download_button(
                    "Download Knowledge Graph HTML",
                    data=html_content,
                    file_name="knowledge_graph.html",
                    mime="text/html",
                )

        except Exception as error:

            st.error(
                f"Knowledge graph generation failed: {error}"
            )


# ============================================================
# 21. APPLICATION FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "AI Scientific Literature Evolution and Research Gap Tracker"
)

st.sidebar.caption(
    "Developed using Python, Streamlit, NLP, Ollama and NetworkX."
)
