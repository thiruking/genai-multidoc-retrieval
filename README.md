# Design and Implementation of a Multidocument Retrieval Agent Using LlamaIndex

## AIM
To design and implement a multidocument retrieval agent using LlamaIndex to extract and synthesize information from multiple research articles, and to evaluate its performance by testing it with diverse queries, analyzing its ability to deliver concise, relevant, and accurate responses.

---

## PROBLEM STATEMENT
Extracting specific details and comparing findings across multiple lengthy research papers manually is time-consuming and prone to oversight. Standard single-document RAG pipelines struggle to dynamically route queries across multiple sources or choose between targeted semantic search and full-document summarization. This experiment addresses the problem by building a function-calling multidocument retrieval agent using LlamaIndex that automatically selects the appropriate vector search or summary tool across three research papers (`Answering.pdf`, `Dynamic_Information_Retrieval.pdf`, and `Chatbot.pdf`).

---

## DESIGN STEPS

### STEP 1: Environment Setup & Model Configuration
Load the OpenAI API key, apply `nest_asyncio` for Jupyter compatibility, register `gpt-4o-mini` in LlamaIndex's model registries, and configure it globally via `Settings.llm`.

### STEP 2: Document Ingestion & Dual-Tool Generation
Read each PDF using `SimpleDirectoryReader` and create two indices per paper: a `VectorStoreIndex` (for targeted semantic search) and a `SummaryIndex` with `tree_summarize` (for high-level summarization). Wrap each query engine as a `QueryEngineTool`, producing 6 tools for 3 papers.

### STEP 3: Agent Initialization & Multi-Query Evaluation
Initialize a `FunctionCallingAgentWorker` wrapped in an `AgentRunner` with all 6 document tools. Evaluate the agent using 5 diverse queries covering single-document extraction, two-paper comparison, and three-paper synthesis.

---

## PROGRAM

```python
from helper import get_openai_api_key
from pathlib import Path
import nest_asyncio, llama_index.llms.openai.utils as u
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex, SummaryIndex
from llama_index.core.tools import QueryEngineTool
from llama_index.llms.openai import OpenAI
from llama_index.core.agent import FunctionCallingAgentWorker, AgentRunner

# 1. Setup & Model Config
get_openai_api_key()
nest_asyncio.apply()
u.ALL_AVAILABLE_MODELS["gpt-4o-mini"] = u.CHAT_MODELS["gpt-4o-mini"] = 128000
u.is_function_calling_model = lambda m: True
Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)

# 2. Vector & Summary Tool Generator
def get_doc_tools(path, name):
    docs = SimpleDirectoryReader(input_files=[path]).load_data()
    v_eng = VectorStoreIndex.from_documents(docs).as_query_engine(similarity_top_k=2)
    s_eng = SummaryIndex.from_documents(docs).as_query_engine(response_mode="tree_summarize")
    return (
        QueryEngineTool.from_defaults(v_eng, name=f"vec_{name}", description=f"Search {name}"),
        QueryEngineTool.from_defaults(s_eng, name=f"sum_{name}", description=f"Summarize {name}")
    )

# 3. Load 3 Papers & Initialize Agent
papers = ["Answering.pdf", "Dynamic_Information_Retrieval.pdf", "Chatbot.pdf"]
tools = [t for p in papers for t in get_doc_tools(p, Path(p).stem)]
print("Number of tools:", len(tools))

agent = AgentRunner(
    FunctionCallingAgentWorker.from_tools(tools, llm=Settings.llm, verbose=True)
)

# 4. Evaluate with Diverse Queries
queries = [
    "What is the main objective and framework of ChatEval (Answering.pdf)?",
    "What problem does DocChat (Dynamic_Information_Retrieval.pdf) address and its results?",
    "What is the objective, methodology, and conclusion of Chatbot.pdf?",
    "Compare ChatEval (Answering.pdf) and DocChat (Dynamic_Information_Retrieval.pdf).",
    "Compare the objectives, methods, and results of all three papers."
]

for q in queries:
    print(f"\nQ: {q}\nA: {agent.query(q)}")
```

---

## OUTPUT

<img width="1667" height="231" alt="image" src="https://github.com/user-attachments/assets/17434d75-4692-429f-a8d7-1af0b838131e" />
<img width="1579" height="517" alt="image" src="https://github.com/user-attachments/assets/609fde26-c631-4e43-b6f4-9e53bb9ec7b7" />
<img width="1575" height="494" alt="image" src="https://github.com/user-attachments/assets/b385b022-6f32-4968-8d7d-1f4c8a3ad615" />




## RESULT
Thus, a multidocument retrieval agent was successfully designed and implemented using LlamaIndex with `VectorStoreIndex`, `SummaryIndex`, and `FunctionCallingAgentWorker`. The agent accurately routed single-document and cross-document queries across all three research papers (`Answering.pdf`, `Dynamic_Information_Retrieval.pdf`, and `Chatbot.pdf`), delivering concise, relevant, and well-synthesized responses.
