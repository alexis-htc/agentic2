# UDA-Hub: Universal Decision Agent

An AI-powered customer support automation system built with LangChain and LangGraph. The agent classifies incoming support tickets, routes each request to a specialized agent, retrieves knowledge base articles via RAG, executes support operations (account lookup, subscription management, refunds), escalates when necessary, and maintains both short-term and long-term memory across sessions.

## Getting Started

These instructions set up the project locally from the `solution` directory and run the assistant from the command line.

### Dependencies

```
Python 3.10+
OpenAI-compatible API key
langchain>=0.2.0
langgraph>=0.6.7
langchain-openai>=0.1.0
langchain-core>=0.2.0
langchain-community>=0.2.0
pydantic>=2.0.0
python-dotenv>=1.0.0
openai>=1.0.0
print-color>=0.4.6
chromadb>=0.4.0
numpy>=1.24.0
pytest>=7.4.0
```

### Installation

1. Create and activate a virtual environment.

```
cd solution/
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies.

```
pip install -r requirements.txt
```

3. Configure environment variables.

```
cp .env.example .env
```

4. Add your API key to `.env`.

```
OPENAI_API_KEY=your_api_key_here
```

5. Set up the databases.

```
python3 01_external_db_setup.py
python3 02_core_db_setup.py
```

6. Run the assistant.

```
python3 03_agentic_app.py
```

## Testing

Run the full test suite (structural tests run without an API key).

```
python3 -m pytest tests/ -v
```

Run end-to-end tests (requires `OPENAI_API_KEY`).

```
OPENAI_API_KEY=your_key python3 -m pytest tests/ -v
```

### Break Down Tests

The test suite covers seven areas:

**Database Setup Tests** confirm that `01_external_db_setup.py` and `02_core_db_setup.py` create all required tables with correct data.

```
pytest tests/test_uda_hub.py::TestExternalDatabase -v
pytest tests/test_uda_hub.py::TestCoreDatabase -v
```

**Knowledge Base Tests** verify that `cultpass_articles.jsonl` contains at least 14 articles with diverse categories (billing, technical, account, subscription, general).

```
pytest tests/test_uda_hub.py::TestKnowledgeArticles -v
```

**Tool Tests** validate each support tool independently:

```
pytest tests/test_uda_hub.py::TestAccountLookupTool -v
pytest tests/test_uda_hub.py::TestSubscriptionManagementTool -v
pytest tests/test_uda_hub.py::TestRefundProcessingTool -v
pytest tests/test_uda_hub.py::TestKnowledgeSearchTool -v
```

**Schema Validation Tests** ensure Pydantic models enforce type constraints.

```
pytest tests/test_uda_hub.py::TestSchemas -v
```

**Workflow Structure Tests** verify the LangGraph graph compiles with all expected nodes.

```
pytest tests/test_uda_hub.py::TestWorkflow -v
```

**Memory Tests** confirm long-term memory storage and retrieval across sessions.

```
pytest tests/test_uda_hub.py::TestLongTermMemory -v
```

**End-to-End Tests** process sample tickets through the full workflow (requires API key).

```
pytest tests/test_uda_hub.py::TestEndToEnd -v
```

Example ticket types for testing:

```
I was charged $19.99 but I cancelled my subscription last week. Can I get a refund?
The CultPass app keeps crashing on my iPhone when I try to book an event.
I forgot my password and can't log into my CultPass account.
I've called three times about a payment issue and nobody can help. I want to speak to a manager.
```

Expected behavior:

- Billing tickets route through `classifier` -> `resolver` with `knowledge_search` and `refund_processing` tools.
- Technical tickets route through `classifier` -> `resolver` with `knowledge_search` for troubleshooting articles.
- Account tickets route through `classifier` -> `resolver` with `knowledge_search` and `account_lookup` tools.
- Critical/complex tickets route through `classifier` -> `escalation` for human handoff.
- Each turn routes through `update_memory` before ending to persist long-term memory.

## Project Instructions

This project implements a multi-agent customer support system with the following deliverables.

### Schema Implementation

`TicketClassification`, `ResolverResponse`, `EscalationResponse`, `SupervisorDecision`, and `MemorySummary` are implemented in `agentic/schemas.py` using Pydantic.

`TicketClassification` includes:

- `category` (Literal: billing, technical, account, subscription, general)
- `urgency` (Literal: low, medium, high, critical)
- `complexity` (Literal: simple, moderate, complex)
- `requires_tool` (bool)
- `reasoning`
- `confidence` (float, 0-1)

`ResolverResponse` includes:

- `answer`
- `sources` (list of KB article IDs)
- `confidence` (float, 0-1)
- `needs_escalation` (bool)
- `tools_invoked`

`SupervisorDecision` includes:

- `next_agent` (Literal: classifier, resolver, escalation, action, end)
- `reasoning`

Validation is enforced with `Literal` field values and confidence bounds between `0` and `1`.

### Workflow Creation and Routing

`agentic/workflow.py` defines the LangGraph workflow:

```
supervisor -> classifier -> supervisor -> resolver -> (escalation?) -> update_memory -> END
```

The workflow uses:

- `StateGraph` for state orchestration
- Supervisor pattern with conditional routing from `supervisor`
- 5 specialized agent nodes: supervisor, classifier, resolver, escalation, action
- `update_memory` for long-term memory persistence
- `InMemorySaver` as the LangGraph checkpointer for short-term memory

The `actions_taken` field uses an `operator.add` reducer so each executed node is accumulated in order.

### Ticket Classification

`classify_ticket` in `agentic/agents/classifier.py` uses `llm.with_structured_output(TicketClassification)` and the `TICKET_CLASSIFICATION_PROMPT` to classify incoming tickets by:

- `category`: billing, technical, account, subscription, general
- `urgency`: low, medium, high, critical
- `complexity`: simple, moderate, complex

The classified ticket determines the supervisor's routing decision. Critical tickets route directly to escalation.

### Agent Nodes

The system includes five specialized agent nodes:

- `supervisor_route` orchestrates the workflow using rule-based fast paths and LLM-based fallback routing.
- `classify_ticket` categorizes tickets by type, urgency, and complexity.
- `resolve_ticket` attempts resolution via RAG knowledge retrieval and support tools using a ReAct agent.
- `escalate_ticket` prepares escalation summaries with context for human agents.
- `execute_action` invokes support operation tools (account lookup, refund, subscription management).

Each node receives `state` and `config`, invokes the LLM with appropriate prompts and tools, records actions taken, and returns updated state with the next routing step.

### Prompt Engineering

`agentic/prompts.py` provides specialized prompts for each agent:

- `TICKET_CLASSIFICATION_PROMPT` classifies tickets with category, urgency, complexity.
- `SUPERVISOR_ROUTING_PROMPT` decides which agent handles the ticket next.
- `RESOLVER_SYSTEM_PROMPT` instructs the resolver to search KB, use tools, cite sources.
- `ESCALATION_SYSTEM_PROMPT` produces structured escalation summaries.
- `MEMORY_SUMMARY_PROMPT` summarizes interactions for long-term storage.

The resolver prompt instructs the model to always search the knowledge base first, cite article IDs, use support tools when needed, and set confidence scores for escalation decisions.

### Tool Implementation

Four tools are implemented in `agentic/tools/` using the LangChain `@tool` decorator.

**`account_lookup`** in `agentic/tools/account_lookup.py`:

- Accepts customer email or ID
- Queries the CultPass database (customers, subscriptions, payments, bookings)
- Returns structured JSON with account details
- Handles not-found cases with clear error messages

**`subscription_management`** in `agentic/tools/subscription_management.py`:

- Supports check, upgrade, downgrade, and cancel actions
- Validates plan transitions (prevents invalid upgrades/downgrades)
- Returns structured operation results with timestamps

**`refund_processing`** in `agentic/tools/refund_processing.py`:

- Checks payment eligibility for refunds
- Processes refunds against the most recent or a specific payment
- Returns refund confirmation with processing timeline

**`knowledge_search`** in `agentic/tools/knowledge_search.py`:

- Performs semantic search via ChromaDB when available
- Falls back to keyword-based scoring over the SQLite knowledge table
- Returns ranked articles with IDs, titles, categories, and content

### State and Memory Persistence

**Short-term memory (session)**:

The workflow is compiled with `InMemorySaver`, allowing LangGraph state to persist by `thread_id`. Within a session, all messages, classifications, tool results, and agent decisions are preserved. State can be inspected via `workflow.get_state(config)`.

**Long-term memory (persistent)**:

`agentic/memory.py` implements `LongTermMemory` backed by SQLite (`memory.db`):

- `resolved_tickets`: stores issue summaries and resolutions indexed by customer
- `customer_memory`: stores inferred preferences (communication style, known issues)
- `conversation_history`: full message logs indexed by session and customer

At the start of each ticket, the system retrieves the customer's past interactions to provide personalized, context-aware responses.

### Knowledge Base

16 support articles in `data/core/cultpass_articles.jsonl` covering:

- **Billing** (4): Subscription pricing, refund policy, payment failures, wallet/credits
- **Technical** (3): App crashes, login issues, mobile app features
- **Account** (3): Password reset, profile updates, data privacy/deletion
- **Subscription** (2): Cancellation, upgrades/downgrades
- **General** (4): Event booking, guest passes, accessibility, contacting support

### Database Setup

**External DB** (`01_external_db_setup.py`): Creates the CultPass customer database with:
- 10 customers with various plans (basic, premium, VIP)
- 10 subscriptions with billing details
- 60+ payment records
- 10 cultural events
- 10 event bookings

**Core DB** (`02_core_db_setup.py`): Creates the UDA-Hub application database with:
- CultPass account and support users
- 5 sample support tickets with messages
- 16 knowledge base articles loaded from JSONL
- Memory database tables for long-term storage

### Example Conversations

Billing example:

```
User: I was charged $19.99 but I cancelled my subscription last week. Can I get a refund?
Agent: Based on our refund policy (KB-005), since you cancelled recently, you are eligible for a refund.
       I've processed a refund of $19.99 to your original payment method.
  [Category: billing | Urgency: medium | Tools: knowledge_search, refund_processing]
```

Technical example:

```
User: The CultPass app keeps crashing when I try to book an event on my iPhone.
Agent: I'm sorry about the crashes. Here are troubleshooting steps from our guide (KB-004):
       1. Force close and restart the app
       2. Check for updates (version 4.2.0+)
       3. Clear app cache
       4. Reinstall if needed
  [Category: technical | Urgency: high | Tools: knowledge_search]
```

Escalation example:

```
User: I've called three times about a payment issue and nobody can help.
Agent: [ESCALATED] I sincerely apologize for the frustrating experience.
       I've escalated your ticket to our senior support team with full context.
  [Category: billing | Urgency: critical | Status: ESCALATED]
```

## Built With

* [LangChain](https://www.langchain.com/) - LLM application framework and tool abstractions
* [LangGraph](https://www.langchain.com/langgraph) - Stateful graph orchestration and checkpointer support
* [ChromaDB](https://www.trychroma.com/) - Vector database for RAG knowledge retrieval
* [Pydantic](https://docs.pydantic.dev/) - Structured output schemas and validation
* [OpenAI Python SDK](https://github.com/openai/openai-python) - OpenAI-compatible model access
* [python-dotenv](https://pypi.org/project/python-dotenv/) - Environment variable loading
* [SQLite](https://www.sqlite.org/) - Lightweight database for customer data and memory
