
import re
import networkx as nx
from pyvis.network import Network


TOPICS = {
    "Large Language Models": [
        "large language model", "llm", "gpt"
    ],
    "Knowledge Graphs": [
        "knowledge graph", "knowledge graphs"
    ],
    "Natural Language Processing": [
        "natural language processing", "nlp"
    ],
    "Machine Learning": [
        "machine learning", "deep learning"
    ],
    "Research Gaps": [
        "research gap", "future work", "future research",
        "limitations", "open problem"
    ],
    "Citation Analysis": [
        "citation analysis", "citation network"
    ],
    "Information Extraction": [
        "information extraction", "entity extraction"
    ]
}


def build_knowledge_graph(papers):
    graph = nx.Graph()

    for filename, paper in papers.items():
        paper_node = f"Paper: {filename}"

        graph.add_node(
            paper_node,
            label=filename,
            node_type="paper",
            title=filename
        )

        text = paper["text"].lower()

        for topic, keywords in TOPICS.items():
            count = sum(
                len(re.findall(re.escape(keyword), text))
                for keyword in keywords
            )

            if count > 0:
                graph.add_node(
                    topic,
                    label=topic,
                    node_type="topic",
                    title=f"{topic}: {count} keyword matches"
                )

                graph.add_edge(
                    paper_node,
                    topic,
                    weight=count,
                    title=f"{count} keyword matches"
                )

    # Connect topics found together in the same paper.
    topic_nodes = [
        node for node, data in graph.nodes(data=True)
        if data.get("node_type") == "topic"
    ]

    for i, topic_a in enumerate(topic_nodes):
        for topic_b in topic_nodes[i + 1:]:
            shared_papers = sum(
                graph.has_edge(f"Paper: {filename}", topic_a)
                and graph.has_edge(f"Paper: {filename}", topic_b)
                for filename in papers
            )

            if shared_papers > 0:
                graph.add_edge(
                    topic_a,
                    topic_b,
                    title=f"Found together in {shared_papers} paper(s)"
                )

    return graph


def save_knowledge_graph(graph):
    net = Network(
        height="650px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#222222"
    )

    net.barnes_hut()

    for node, data in graph.nodes(data=True):
        is_paper = data.get("node_type") == "paper"

        net.add_node(
            node,
            label=data.get("label", node),
            title=data.get("title", node),
            color="#F4A261" if is_paper else "#4C9AFF",
            size=30 if is_paper else 20
        )

    for source, target, data in graph.edges(data=True):
        net.add_edge(
            source,
            target,
            title=data.get("title", ""),
            value=max(1, data.get("weight", 1))
        )

    output_file = "knowledge_graph.html"
    net.write_html(output_file)

    return output_file
