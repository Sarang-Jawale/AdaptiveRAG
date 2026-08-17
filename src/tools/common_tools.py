"""
Shared utility functions used across the RAG pipeline.
"""

from src.llms.openai import llm


async def enhance_description_with_llm(user_description: str) -> str:
    """
    Rewrite a user-provided document description into a precise retriever
    tool instruction, using the LLM.

    The result is stored in Qdrant payload and MongoDB; it is never written
    to description.txt (that runtime file has been removed in V2).
    """
    prompt = (
        f'Rewrite the following document description to clearly state what this '
        f'document contains and what kinds of questions it can answer. '
        f'Be concise and specific.\n\n'
        f'Description: "{user_description}"\n\n'
        f'Improved description:'
    )
    response = await llm.ainvoke(prompt)
    return response.content.strip()
