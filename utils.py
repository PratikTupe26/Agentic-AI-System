# utils.py
def extract_context(docs):
    """Combine document contents into a single string for LLM context"""
    return "\n".join([doc.page_content for doc in docs])