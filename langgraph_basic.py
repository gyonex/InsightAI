from typing import TypedDict
from langgraph.graph import START,END,StateGraph

class AgentState(TypedDict):

    message:str

def greeting_node(state:AgentState):
    print("Node Received ",state['message'])

    return {
        "message":state['message']+ " Welcome to LangGraph"    }

def uppercase_node(state:AgentState):
    return{
        'message':state['message'].upper()
    }

def route_message(state:AgentState):

    if len(state['message'])>10:
        return 'uppercase'
    return 'end'


graph_builder=StateGraph(AgentState)

graph_builder.add_node('greeting',greeting_node)
graph_builder.add_node('uppercase',uppercase_node)

graph_builder.add_edge(START,'greeting')
graph_builder.add_conditional_edges(
    'greeting',route_message,
    {
        'uppercase':'uppercase',
        'end':END
    }
)

graph_builder.add_edge('uppercase',END)

graph=graph_builder.compile()

result=graph.invoke({
    "message":" Hello"
})

print(result)