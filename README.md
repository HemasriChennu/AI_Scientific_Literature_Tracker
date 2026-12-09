# AI Scientific Literature Tracker

## 1. Project Overview

AI Scientific Literature Tracker is a web-based application developed using Python and Streamlit. It helps researchers analyze scientific research papers, generate summaries, identify research gaps, discover research trends, compare research papers, and visualize relationships between research concepts.

The application combines text processing, machine learning, data analysis, and AI-powered analysis to support scientific literature review.

## 2. Project Features

The application contains nine modules:

1. **Home** – Provides an overview of the application.
2. **Upload Research Papers** – Uploads PDF research papers and extracts their text.
3. **Paper Summary** – Generates summaries of uploaded research papers.
4. **Research Analysis** – Performs analysis of research paper content.
5. **Research Trends** – Identifies frequently occurring research topics and displays visualizations.
6. **Research Gaps** – Helps identify potential gaps in scientific literature.
7. **AI Research Gap Analysis** – Uses AI to analyze research gaps.
8. **Research Paper Comparison** – Compares multiple research papers.
9. **Knowledge Graph** – Visualizes relationships between research concepts.

## 3. Technologies Used

- Python
- Streamlit
- Pandas
- PyPDF
- Scikit-learn
- Requests
- NetworkX
- PyVis
- Ollama (for local AI analysis)

## 4. Project Requirements

- Python 3.x
- Visual Studio Code (recommended)
- Required Python packages
- Ollama (for AI-powered analysis)

## 5. Installation and Setup

### Step 1: Open the project folder

Open the project directory in Visual Studio Code.

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the virtual environment

For Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install the required packages

```bash
pip install -r requirements.txt
```

## 6. Running the Application

Run the following command in the VS Code terminal:

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 7. Ollama Configuration

Ollama is used for local AI-powered research analysis.

The application uses the `llama3.2` model as its default model.

Make sure Ollama is installed, running, and the required model is available before using AI-powered features.

To download the model:

```bash
ollama pull