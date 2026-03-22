# agent.py
from langgraph.graph import StateGraph
from langchain_huggingface import HuggingFaceEndpoint
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from rag import build_vectorstore, keyword_search
from utils import extract_context

# Hugging Face LLM (open-source model)
llm = HuggingFaceEndpoint(
    repo_id="google/flan-t5-large",  # free inference API
    task="text2text-generation",
    temperature=0.7,
    max_new_tokens=512
)

# Vector RAG setup
vectorstore = build_vectorstore()

# LangGraph workflow
graph = StateGraph()

# Planner Node: decides which agent to call
@graph.node(name="planner")
def planner(state):
    query = state["input"]
    if "architecture" in query.lower() or "design pattern" in query.lower():
        next_agent = "research_agent"
    else:
        next_agent = "llm_agent"
    return {"next": next_agent, "query": query}

# Research Agent Node
@graph.node(name="research_agent")
def research_agent(state):
    query = state["query"]
    docs = vectorstore.similarity_search(query, k=3)
    if not docs:
        docs = keyword_search(query)
    context = extract_context(docs)
    prompt = PromptTemplate.from_template(
        "You are a Software Architecture Research Assistant.\n"
        "Analyze the following context and answer the question.\n"
        "Context: {context}\nQuestion: {query}\nAnswer:"
    )
    llm_chain = LLMChain(llm=llm, prompt=prompt)
    answer = llm_chain.run(query=query, context=context)
    return {"output": answer}

# Direct LLM Node (fallback)
@graph.node(name="llm_agent")
def llm_agent(state):
    query = state["query"]
    answer = llm.invoke(query)
    return {"output": answer}

# Orchestrator
def run_agentic_ai(input_text):
    state = {"input": input_text}
    next_state = graph.run(state, start="planner")
    return next_state["output"]