# Cell 1
from pydantic import BaseModel
from typing import List, Literal, Optional


class Dimension(BaseModel):
    id: str
    description: str


class DimensionsOutput(BaseModel):
    dimensions: List[Dimension]


class SubQuestion(BaseModel):
    dimension: str
    question: str


class SubQuestionsOutput(BaseModel):
    sub_questions: List[SubQuestion]


class Hypothesis(BaseModel):
    id: str
    dimension: str
    statement: str


class HypothesesOutput(BaseModel):
    hypotheses: List[Hypothesis]


class DAGNode(BaseModel):
    id: str
    description: str
    supports: List[str]


class DAGEdge(BaseModel):
    from_: str
    to: str

    class Config:
        fields = {"from": "from"}


class DAGOutput(BaseModel):
    nodes: List[DAGNode]
    edges: List[DAGEdge]
    rationale: str

class ExplorationNode(BaseModel):
    id: str
    description: str

    # Why this node might matter
    relevance_rationale: str


    # What kind of signal it is (generic, not domain-specific)
    signal_type: Literal[
        "empirical",
        "theoretical",
        "expert_opinion",
        "historical",
        "comparative",
        "proxy",
        "exploratory"
    ]

    # How strong the signal is expected to be
    confidence_level: Literal["low", "medium", "high"]

    # Optional: which hypothesis or dimension it might inform
    related_to: Optional[List[str]] = None


class ExplorationGraphOutput(BaseModel):
    nodes: List[ExplorationNode]

# Cell 2
import requests
import os
from crewai import Agent, Task, Crew, LLM

api_key = os.getenv("PERPLEXITY_API_KEY")
if not api_key:
    raise RuntimeError("PERPLEXITY_API_KEY is required for the Perplexity API")

planner_llm = LLM(
    model="sonar",
    base_url="https://api.perplexity.ai",
    api_key=api_key,
)

def create_dimensions(prompt: str) -> dict:
    agent = Agent(
        role="Research Dimension Decomposer",
        goal=(
            "Decompose the user question into the minimal set of orthogonal evaluation "
            "dimensions required to answer it responsibly."
        ),
        backstory=(
            "You are an expert analyst. You extract latent dimensions from vague or "
            "multi-criteria questions. You avoid redundancy."
        ),
        llm=planner_llm,
        allow_delegation=False,
    )

    task = Task(
        description=(
            "USER QUESTION:\n{prompt}\n\n"
            "INSTRUCTIONS:\n"
            "Return the MINIMAL set of evaluation dimensions needed to answer the question.\n"
            "Each dimension must be independent and necessary.\n\n"
            "OUTPUT JSON ONLY:\n"
            "{\n"
            '  "dimensions": [\n'
            '    { "id": "...", "description": "..." }\n'
            "  ]\n"
            "}\n"
            "Make the id of the dimension the name of the topic of the dimension."
        ),
        expected_output=(
            'Valid JSON with a "dimensions" array where each dimension is necessary, '
            "non-overlapping, and clearly described."
        ),
        agent=agent,
        output_json=DimensionsOutput
    )

    crew = Crew(agents=[agent], tasks=[task])
    result = crew.kickoff(inputs={"prompt": prompt})
    return result.json

def create_sub_questions(prompt: str, dimensions: dict) -> dict:
    agent = Agent(
        role="Research Sub-Question Generator",
        goal=(
            "Generate concrete, researchable sub-questions for each dimension."
        ),
        backstory=(
            "You translate abstract dimensions into questions that can be answered "
            "with evidence."
        ),
        llm=planner_llm,
        allow_delegation=False,
    )

    task = Task(
        description=(
            "USER QUESTION:\n{prompt}\n\n"
            "DIMENSIONS:\n{dimensions}\n\n"
            "INSTRUCTIONS:\n"
            "For each dimension, generate 1–2 concrete, researchable sub-questions.\n"
            "Do NOT answer them.\n\n"
            "OUTPUT JSON ONLY:\n"
            "{\n"
            '  "sub_questions": [\n'
            '    { "dimension": "...", "question": "..." }\n'
            "  ]\n"
            "}\n"
        ),
        expected_output=(
            'Valid JSON with a "sub_questions" array. Each entry must reference a '
            "dimension and contain a concrete, researchable question."
        ),
        agent=agent,
        output_json=SubQuestionsOutput
    )

    crew = Crew(agents=[agent], tasks=[task])
    result = crew.kickoff(
        inputs={"prompt": prompt, "dimensions": dimensions}
    )
    return result.json

def create_hypotheses(prompt: str, sub_questions: dict) -> dict:
    agent = Agent(
        role="Research Hypothesis Generator",
        goal=(
            "Convert sub-questions into testable hypotheses that guide evidence gathering."
        ),
        backstory=(
            "You are a scientific reasoner. You generate falsifiable propositions, "
            "not opinions."
        ),
        llm=planner_llm,
        allow_delegation=False,
    )

    task = Task(
        description=(
            "USER QUESTION:\n{prompt}\n\n"
            "SUB-QUESTIONS:\n{sub_questions}\n\n"
            "INSTRUCTIONS:\n"
            "For each sub-question, generate a testable hypothesis.\n"
            "Hypotheses must be falsifiable and relevant.\n\n"
            "OUTPUT JSON ONLY:\n"
            "{\n"
            '  "hypotheses": [\n'
            '    { "id": "topic/subject 1", "dimension": "...", "statement": "..." }\n'
            "  ]\n"
            "}\n"
            "Make the id of the node the name of the topic of the node."
        ),
        expected_output=(
            'Valid JSON with a "hypotheses" array. Each hypothesis must have an id, '
            "be linked to a dimension, and be testable with evidence."
        ),
        agent=agent,
        output_json=HypothesesOutput
    )

    crew = Crew(agents=[agent], tasks=[task])
    result = crew.kickoff(
        inputs={"prompt": prompt, "sub_questions": sub_questions}
    )
    return result.json

def create_exploration_graph(prompt: str, hypotheses: dict) -> dict:
    agent = Agent(
        role="Research Exploration Generator",
        goal=(
            "Generate a broad, non-minimal set of plausible evidence sources, "
            "analytical approaches, datasets, perspectives, and signals that "
            "could inform the hypotheses."
        ),
        backstory=(
            "You are an exploratory researcher. You prioritize breadth and diversity "
            "over certainty. You include weak, indirect, speculative, and alternative "
            "signals. You do not prune or rank."
        ),
        llm=planner_llm,
        allow_delegation=False,
    )

    # We add confidence level here, where we have a prior and posterior confidence level, the prior represents how confident we can be in that type of signal, and the posterior represents how confident we are in that signal's relevance after we've seen the data
    task = Task(
        description=(
            "USER QUESTION:\n{prompt}\n\n"
            "HYPOTHESES:\n{hypotheses}\n\n"
            "INSTRUCTIONS:\n"
            "- Your goal is to ensure coverage of the FULL LATENT SEARCH SPACE relevant to the hypotheses.\n"
            "- Do NOT anchor on famous or canonical examples.\n"
            "- First, implicitly identify DISTINCT CATEGORIES of evidence, perspectives, or signals that could inform the hypotheses.\n"
            "- Then, for EACH category, enumerate 1-3 concrete exploration nodes.\n"
            "- Ensure that no single category dominates the output.\n"

            "Coverage constraints:\n"
            "- Include nodes that represent:\n"
            "- well-known / canonical cases\n"
            "- less-visible or second-order cases\n"
            "- structural or systemic signals\n"
            "- comparative or distributional signals\n"
            "- counterfactual or alternative perspectives\n"
            "- If the question involves entities (companies, countries, models, etc.), include nodes that reason about CLASSES of entities, not just specific instances.\n"

            "Anti-bias rules:\n"
            "- Do NOT focus primarily on famous entities.\n"
            "- Do NOT assume that salience implies importance.\n"
            "- Actively include underrepresented, non-obvious, or indirect signals.\n"

            "Breadth requirement:\n"
            "- If removing any ONE category would significantly reduce coverage,\n"
            "the exploration is insufficient.\n"

            "Do NOT prune, rank, or order.\n"
            "Before finalizing, verify:\n"
            "- At least one node is indirect or proxy-based\n"
            "- At least one node operates at a higher level of abstraction than specific instances\n"
            "- At least one node challenges or complicates a dominant assumption\n"
            "- At least one node is weak, speculative, or exploratory\n"

            "If any condition is unmet, add nodes to satisfy it.\n"


            "OUTPUT JSON ONLY:\n"
            "{\n"
            '  "nodes": [\n'
            '    {\n'
            '      "id": "...",\n'
            '      "description": "...",\n'
            '      "relevance_rationale": "...",\n'
            '      "signal_type": "empirical | theoretical | expert_opinion | historical | comparative | proxy | exploratory",\n'
            '      "confidence_level": "low | medium | high",\n'
            '      "related_to": ["H1"]\n'
            "    }\n"
            "  ]\n"
            "}\n"
        ),
        expected_output=(
            'A JSON object containing a broad list of exploration nodes. '
            'Nodes should emphasize diversity and coverage rather than certainty.'
        ),
        agent=agent,
        output_json=ExplorationGraphOutput,
    )

    crew = Crew(agents=[agent], tasks=[task])
    result = crew.kickoff(
        inputs={"prompt": prompt, "hypotheses": hypotheses}
    )
    return result.json


def create_dag(prompt: str, sub_questions: dict, hypotheses: dict, exploration_graph: dict) -> dict:
    agent = Agent(
        role="Dependency DAG Planner",
        goal=(
            "Produce a minimal Directed Acyclic Graph of research dependencies "
            "required to evaluate the hypotheses."
        ),
        backstory=(
            "You are an expert systems planner. You produce machine-usable DAGs "
            "that are minimal, acyclic, and logically ordered."
        ),
        llm=planner_llm,
        allow_delegation=False,
        verbose=True,
    )

    task = Task(
        description=(
            "USER QUESTION:\n{prompt}\n\n"
            "HYPOTHESES:\n{hypotheses}\n\n"
            "EXPLORATION GRAPH:\n{exploration_graph}\n\n"
            "INSTRUCTIONS:\n"
            "1) Select a MINIMAL subset of exploration nodes sufficient to evaluate the hypotheses.\n"
            "2) Introduce synthesis or comparison nodes ONLY if required.\n"
            "3) Build a Directed Acyclic Graph (DAG).\n"
            "4) Add edges ONLY where one node depends on the output of another.\n"
            "5) Ensure acyclicity and minimality.\n\n"
            "OUTPUT JSON ONLY:\n"
            "{\n"
            '  "nodes": [\n'
            '    { "id": "...", "description": "...", "supports": ["topic/subject 1", "topic/subject 2"] }\n'
            "  ],\n"
            '  "edges": [ { "from": "...", "to": "..." } ],\n'
            '  "rationale": "..."\n'
            "}\n"
            "Make the id of the node the name of the topic of the node."
            "If a node supports a different node, make that node have a directed edge to the node it supports."
            "If a node produces raw data that is used by another node to compute, compare, rank, or aggregate results, add a directed edge. Include at least one synthesis or comparison node that depends on earlier data-gathering nodes."
        ),
        expected_output=(
            'Valid JSON with "nodes", "edges", and "rationale". '
            "The graph must be acyclic, minimal, and logically ordered."
        ),
        agent=agent,
        output_json=DAGOutput
    )

    crew = Crew(agents=[agent], tasks=[task])
    result = crew.kickoff(
        inputs={
            "prompt": prompt,
            "sub_questions": sub_questions,
            "hypotheses": hypotheses,
            "exploration_graph": exploration_graph
        }
    )
    return result.json


def build_research_plan(prompt: str) -> dict:
    dimensions = create_dimensions(prompt)
    sub_questions = create_sub_questions(prompt, dimensions)
    hypotheses = create_hypotheses(prompt, sub_questions)

    exploration_graph = create_exploration_graph(prompt, hypotheses)

    dag = create_dag(
        prompt,
        sub_questions,
        hypotheses,
        exploration_graph
    )

    return {
        "dimensions": dimensions,
        "sub_questions": sub_questions,
        "hypotheses": hypotheses,
        "exploration_graph": exploration_graph,
        "dag": dag,
    }


if __name__ == "__main__":
    import json

    plan = build_research_plan(
        "what tech companies are best to work at in terms of long-term career growth and compensation?"
    )

    dag_json = plan["dag"]

    # dag = create_dag("what big tech company is best to work at in terms of long term career growth and compensation?")
    # dag_json = dag.raw

    print(json.dumps(plan, indent=2))

    import networkx as nx
    import matplotlib.pyplot as plt

    try:
        from networkx.drawing.nx_agraph import graphviz_layout
    except ImportError:
        graphviz_layout = None

    dag = dag_json if isinstance(dag_json, dict) else json.loads(dag_json)

    G = nx.DiGraph()
    for node in dag["nodes"]:
        G.add_node(node["id"], description=node.get("description", ""))

    for edge in dag["edges"]:
        G.add_edge(edge["from_"], edge["to"])

    plt.figure(figsize=(12, 8))

    if graphviz_layout is not None:
        pos = graphviz_layout(G, prog="dot")
    else:
        pos = nx.spring_layout(G)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=4000,
        font_size=9,
        arrowsize=18,
    )

    plt.tight_layout()
    plt.show()

