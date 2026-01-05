Project: Autonomous Research & Decision Agent with Verifiable Outputs
One-line descriptionBuild an AI system that can take an open-ended research question, decompose it into sub-tasks, retrieve evidence, run tools, verify claims, and produce a defensible final output with traceable reasoning and evaluation metrics.
This is not a chatbot. It is a decision system.

Why this project works at top companies
Top AI teams (OpenAI, Anthropic, Google DeepMind, Meta, etc.) do not hire for prompt fluency. They hire for:
	•	Systems thinking
	•	Reliability under uncertainty
	•	Evaluation rigor
	•	Tool orchestration
	•	Data and feedback loops
This project touches all of those.

Core capabilities you must implement
If any of these are missing, the project becomes a toy.
1. Task decomposition & planning
	•	Convert a user goal into a DAG of sub-tasks
	•	Explicit plan representation (JSON, graph, or state machine)
	•	Ability to revise the plan mid-execution
Skills demonstrated:
	•	Agent architecture
	•	Long-horizon reasoning
	•	State management

2. Tool execution layer
Your agent must call real tools, not hallucinate.
Examples:
	•	Web search
	•	Document retrieval
	•	Python execution
	•	SQL over a dataset
	•	External APIs
You must handle:
	•	Tool failure
	•	Timeouts
	•	Partial results
	•	Retries with modified inputs
Skills demonstrated:
	•	Tool abstraction
	•	Error handling
	•	Production-grade robustness

3. Evidence-grounded reasoning
Every claim must be:
	•	Backed by retrieved evidence
	•	Linked to a source
	•	Rejectable if confidence is low
No “best guess” answers.
Skills demonstrated:
	•	RAG done correctly
	•	Epistemic humility
	•	Trustworthiness

4. Verification and critique pass
Add a second model pass that:
	•	Checks factual claims
	•	Flags unsupported assertions
	•	Scores confidence
	•	Forces revision if thresholds are not met
This is non-optional.
Skills demonstrated:
	•	Self-critique
	•	Model orchestration
	•	Safety-style reasoning

5. Evaluation framework
You must define:
	•	Success metrics (accuracy, coverage, latency, cost)
	•	Regression tests
	•	Automated eval runs across prompts
If you cannot measure it, it does not count.
Skills demonstrated:
	•	ML engineering maturity
	•	Scientific thinking
	•	Production readiness

What to build it for (pick one domain)
Choose a domain where correctness matters:
	•	Financial research summaries
	•	Legal case analysis
	•	Scientific literature review
	•	Enterprise internal knowledge analysis
	•	Competitive intelligence
Domain seriousness matters more than novelty.

Tech stack (suggested, not mandatory)
	•	Python
	•	Async execution
	•	Vector store (FAISS / pgvector)
	•	Typed tool interfaces
	•	Structured outputs (Pydantic or JSON schema)
	•	Simple UI or CLI
	•	Logging + tracing

What a strong README should include
Top engineers will scan this first.
	•	System architecture diagram
	•	Failure cases
	•	Design tradeoffs
	•	Evaluation results
	•	What breaks and why
	•	What you would do next with more time
This matters more than model choice.