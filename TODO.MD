# InsightAI - TODO

This file tracks future improvements and features for the project.
These are not blockers for development and will be implemented after the core functionality is complete.

---

# 🔧 Cleaning Tools

## High Priority

- [ ] Save cleaned datasets inside an `outputs/` folder instead of the project root.
- [ ] Return the full file path after saving a dataset.
- [ ] Improve docstrings for all cleaning tools so the LLM better understands when to use each tool.
- [ ] Create helper functions to reduce repeated validation logic (`validate_column`, `validate_numeric_column`) once more tools are implemented.

## Medium Priority

- [ ] Report how many values were filled when replacing missing values.
- [ ] Report when no missing values exist instead of always returning success.
- [ ] Handle edge cases for `fill_missing_with_mode()` (empty dataset, empty column).

## Advanced Features

- [ ] Allow removing duplicates based on selected columns.
- [ ] Support thresholds when dropping missing rows/columns.
- [ ] Add a preview mode before destructive operations.
- [ ] Implement undo/rollback using the `checkpoints/` folder.

---

# 📊 Encoding Tools

- [ ] Label Encoding
- [ ] One-Hot Encoding
- [ ] Ordinal Encoding
- [ ] Target Encoding (Optional)
- [ ] Frequency Encoding (Optional)

---

# 📈 Scaling Tools

- [ ] Standard Scaler
- [ ] Min-Max Scaler
- [ ] Robust Scaler
- [ ] Max Absolute Scaler
- [ ] Normalizer

---

# 🧠 Feature Engineering

- [ ] Polynomial Features
- [ ] Feature Selection
- [ ] Date & Time Feature Extraction
- [ ] Interaction Features
- [ ] Binning / Discretization

---

# 📉 Visualization Tools

- [ ] Histogram
- [ ] Box Plot
- [ ] Scatter Plot
- [ ] Line Plot
- [ ] Bar Chart
- [ ] Correlation Heatmap
- [ ] Pair Plot (Optional)
- [ ] Missing Value Visualization

---

# 🤖 Machine Learning Tools

## Data Splitting

- [ ] Train-Test Split

## Regression

- [ ] Linear Regression
- [ ] Decision Tree Regressor
- [ ] Random Forest Regressor

## Classification

- [ ] Logistic Regression
- [ ] Decision Tree Classifier
- [ ] Random Forest Classifier

## Clustering (Optional)

- [ ] K-Means
- [ ] DBSCAN

## Evaluation

- [ ] Regression Metrics
- [ ] Classification Metrics
- [ ] Confusion Matrix
- [ ] ROC-AUC
- [ ] Cross Validation

---

# 🤖 Agent Improvements

## High Priority

- [ ] Replace hardcoded tool registration with module-level tool lists.
- [ ] Replace `print()` debugging with Python `logging`.
- [ ] Generate dynamic `thread_id` values instead of using `"1"`.

## Medium Priority

- [ ] Add conversation/session management.
- [ ] Improve tool selection prompts.
- [ ] Add better error recovery inside the agent.
- [ ] Add execution timing for each tool.

## Advanced Features

- [ ] Multi-agent workflow.
- [ ] Human-in-the-loop approval for destructive operations.
- [ ] Tool usage analytics.
- [ ] Agent memory summarization.

---

# 🌐 Backend API

- [ ] Build FastAPI backend.
- [ ] Upload dataset endpoint.
- [ ] Chat endpoint.
- [ ] Dataset summary endpoint.
- [ ] Reset session endpoint.
- [ ] Download processed dataset endpoint.

---

# ⚛️ Frontend (React)

- [ ] Create React project.
- [ ] Dataset upload page.
- [ ] Chat interface.
- [ ] Dataset overview panel.
- [ ] Tool execution history.
- [ ] Download processed dataset.
- [ ] Responsive UI.

---

# 🐳 Docker

- [ ] Dockerize backend.
- [ ] Dockerize frontend.
- [ ] Docker Compose configuration.

---

# 🚀 Deployment

- [ ] Deploy FastAPI backend.
- [ ] Deploy React frontend.
- [ ] Configure environment variables.
- [ ] Configure production database.
- [ ] Add CI/CD pipeline.
- [ ] Write deployment guide.

---

# 📚 Documentation

- [ ] Improve README.
- [ ] Add architecture diagram.
- [ ] Add API documentation.
- [ ] Add installation guide.
- [ ] Add contribution guide.

---

# 🧹 Technical Debt

- [ ] Improve code formatting (PEP 8 consistency).
- [ ] Refactor repeated validation logic across all tool modules.
- [ ] Standardize tool docstrings.
- [ ] Standardize return messages across all tools.
- [ ] Improve project folder structure after backend is complete.