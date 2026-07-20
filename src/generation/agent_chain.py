import logging
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_vertexai import ChatVertexAI
from langchain_classic.tools.retriever import create_retriever_tool
from configs.settings import settings
from src.generation.tools import calculate_financial_delta

logger = logging.getLogger(__name__)

class AgenticPipeline:
    """A tool-calling agent that satisfies the function calling requirement."""
    def __init__(self, retriever):
        self.retriever = retriever
        self.llm = ChatVertexAI(
            model_name=settings.gemini_model,
            project=settings.gcp_project,
            location=settings.gcp_location,
            temperature=0.0
        )
        self.agent_executor = self._build_agent()
        self.last_retrieved_docs = []
        try:
            from langfuse.langchain import CallbackHandler
            self.langfuse_handler = CallbackHandler()
            self.callbacks = [self.langfuse_handler]
        except ImportError as e:
            self.callbacks = []
            logger.error(f"🚨 CRITICAL: langfuse is not installed or failed to initialize. Tracing is disabled! Error: {e}")
            print(f"🚨 CRITICAL: langfuse tracing disabled: {e}")

    def _build_agent(self) -> AgentExecutor:
        retriever_tool = create_retriever_tool(
            self.retriever,
            "ifc_report_retriever",
            "Search and return information from the IFC 2024 Annual Report."
        )
        
        tools = [retriever_tool, calculate_financial_delta]
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an AI assistant analyzing the IFC 2024 Annual Report. Use the provided tools to search the report and calculate financial metrics when appropriate."),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        
        agent = create_tool_calling_agent(self.llm, tools, prompt)
        return AgentExecutor(agent=agent, tools=tools, verbose=True)

    def get_retrieved_docs(self, question: str) -> list:
        # For the agent, we just do a direct retrieval query to populate the UI
        self.last_retrieved_docs = self.retriever.invoke(question)
        return self.last_retrieved_docs

    def generate_stream(self, question: str):
        """Simulate streaming for the agent response."""
        response = self.agent_executor.invoke({"input": question}, config={"callbacks": self.callbacks})
        # AgentExecutor doesn't natively stream final output easily without callbacks,
        # so we yield the final result for UI compatibility.
        yield response.get("output", "")
