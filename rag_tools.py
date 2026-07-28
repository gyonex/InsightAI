from langchain_core.tools import tool
from rag import retriever

@tool
def knowledge_retriever(query:str)->str:
    '''Retrieve relevant information about ABC technologies
    from the company knowledge base 

     Use this tool only for questions related to ABC Technologies.
    Do not use this tool for general knowledge questions.
    '''
    documents=retriever.invoke(query)   
    context='\n\n'.join(
        document.page_content for document in documents

    )
    return context

