"""
OpenAI LLM and embeddings singletons.

api_key is passed only when explicitly configured; otherwise OpenAI falls
back to the OPENAI_API_KEY environment variable.  This lets tests set a
fake key in os.environ without needing a real .env file.

Import as:
    from src.llms.openai import llm, embeddings
"""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.config.settings import settings

_api_key = settings.OPENAI_API_KEY or None  # None → OpenAI reads OPENAI_API_KEY env var

llm = ChatOpenAI(
    model="gpt-4o",
    api_key=_api_key,
    temperature=0,
)

embeddings = OpenAIEmbeddings(
    model="text-embedding-ada-002",
    api_key=_api_key,
)
