                    User
                      │
     Upload Dataset + Ask Question
                      │
                      ▼
              React Frontend
                      │
                      ▼
              FastAPI Backend
                      │
                      ▼
           LangGraph Supervisor Agent
                      │
      ┌───────────────┼────────────────┐
      │               │                │
      ▼               ▼                ▼
 Dataset Manager   Knowledge RAG   Conversation Memory
      │
      ▼
 Active DataFrame
      │
      ▼
     Inspection
(dataset summary, missing values,
duplicates, data types, etc.)
      │
      ▼
  Preprocessing Planner
      │
      ├── Creates an execution plan
      ├── Decides which preprocessing steps are needed
      ├── Requests human approval for risky actions
      └── Executes the approved plan
              │
              ▼
      Cleaning Tools
              ▼
      Encoding Tools
              ▼
      Scaling Tools
              ▼
  Feature Engineering Tools
              ▼
   Visualization / EDA Tools
              ▼
    Machine Learning Tools
              ▼
      Report Generator
              ▼
        Final Report