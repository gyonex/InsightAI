from typing import TypedDict,Annotated

from langchain_core.messages import AnyMessage,HumanMessage
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

from llm import llm
from rag_tools import knowledge_retriever
from tools.inspection_tools import inspection_tools

from tools.cleaning_tools import cleaning_tools
from tools.encoding_tools import encoded_tools
from tools.scaling_tools import scaling_tools
from tools.transformation_tools import transformation_tools
from tools.feature_engineering_tools import feature_engineering_tools
from tools.visualization_tools import visualization_tools

class AgentState(TypedDict):
    messages:Annotated[list[AnyMessage],add_messages]

tools = [
    # RAG
       knowledge_retriever,
       *inspection_tools,
       *cleaning_tools,
       *encoded_tools,
       *scaling_tools,
       *transformation_tools,
       *feature_engineering_tools,
       *visualization_tools
       ]

llm_with_tools = llm.bind_tools(tools)

def agent_node(state:AgentState):
    response=llm_with_tools.invoke(state['messages'])

    if response.tool_calls:
        for tool_call in response.tool_calls:
            print('Tool called:',tool_call['name'])
            print('Arguments:',tool_call['args'])


    return {
        'messages':[response]
    }

def should_continue(state:AgentState):
    last_message=state['messages'][-1]

    if last_message.tool_calls:
        return 'tools'
    
    return 'end'

tool_node = ToolNode(tools)

graph_builder=StateGraph(AgentState)

graph_builder.add_node('agent',agent_node)
graph_builder.add_node('tools',tool_node)

graph_builder.add_edge(START,'agent')
graph_builder.add_conditional_edges(
    'agent',
    should_continue,
    {
        'tools':'tools',
        'end':END
    }
)
graph_builder.add_edge('tools','agent')

conn = sqlite3.connect(
    'checkpoint/checkpoints.sqlite',
    check_same_thread=False
)
memory=SqliteSaver(conn)

graph=graph_builder.compile(
    checkpointer = memory
)

config={
    'configurable':{
        'thread_id':'1'
    }
}

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    try:
        result = graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config
     )
        print("AI:", result["messages"][-1].content)

    except Exception as e:
        print("AI: Something went wrong . Please try again")
        print("Error:",e)        


