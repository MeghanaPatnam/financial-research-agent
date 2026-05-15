# 📈 Financial Market Research Multi-Agent System

An autonomous multi-agent system for deep financial and market research, built with **LangGraph**, **AutoGen**, and **Anthropic Claude**. Given any financial query (stock, sector, macro trend, earnings, etc.), the system decomposes it into sub-tasks, routes them across specialized agents, critiques the analysis, and delivers a structured research report.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────┐
│ Planner     │  Decomposes query into sub-tasks, assigns to agents
└──────┬──────┘
       │
  ┌────┴────┐
  │         │
  ▼         ▼
┌────────┐ ┌────────────┐
│ Market │ │  Analyst   │  Runs in parallel via LangGraph
│ Data   │ │  Agent     │
│ Agent  │ └─────┬──────┘
└───┬────┘       │
    └─────┬──────┘
          ▼
    ┌───────────┐
    │  Critic   │  Reviews, challenges, flags gaps
    │  Agent    │
    └─────┬─────┘
          ▼
    ┌───────────┐
    │ Synthesis │  Final structured research report
    │  Agent    │
    └───────────┘
```

### Agents

| Agent | Role | Framework |
|-------|------|-----------|
| **Planner** | Breaks query into sub-tasks, manages routing | LangGraph node |
| **Market Data** | Fetches prices, news, financials via tools | AutoGen + tools |
| **Analyst** | Interprets data, identifies trends & signals | AutoGen |
| **Critic** | Challenges assumptions, checks for gaps | AutoGen |
| **Synthesis** | Writes final structured report | LangGraph node |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Anthropic API key

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/financial-research-agent.git
cd financial-research-agent

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
# Add your Anthropic API key to .env
```

### Run

```bash
# Interactive CLI
python main.py

# Single query
python main.py --query "Analyze Tesla's competitive position in the EV market"

# Save report to file
python main.py --query "What are the macro risks for tech stocks in 2025?" --output outputs/report.md
```

---

## 📁 Project Structure

```
financial-research-agent/
├── main.py                  # Entry point
├── requirements.txt
├── .env.example
├── agents/
│   ├── planner.py           # Planner agent (LangGraph node)
│   ├── market_data.py       # Market Data agent (AutoGen)
│   ├── analyst.py           # Analyst agent (AutoGen)
│   ├── critic.py            # Critic agent (AutoGen)
│   └── synthesis.py         # Synthesis agent (LangGraph node)
├── graph/
│   ├── state.py             # Shared state schema (TypedDict)
│   └── workflow.py          # LangGraph workflow definition
├── tools/
│   ├── search.py            # Web search tool (DuckDuckGo)
│   ├── finance.py           # Financial data tools (yfinance)
│   └── news.py              # News fetching tools
└── utils/
    ├── llm.py               # Anthropic Claude client setup
    └── formatting.py        # Report formatting helpers
```

---

## 🔧 How It Works

1. **Planner** receives the user query and uses Claude to decompose it into 3–5 research sub-tasks, deciding which agents handle which parts.
2. **Market Data Agent** (AutoGen) uses tools to fetch real-time stock prices, earnings data, and financial news.
3. **Analyst Agent** (AutoGen) interprets the data: trend analysis, ratio calculations, comparative signals.
4. **Critic Agent** (AutoGen) reviews the Analyst's output — flags weak reasoning, missing context, or contradictory signals.
5. **Synthesis Agent** receives all outputs and writes a clean, structured research report in Markdown.

LangGraph manages the state machine — including conditional edges (e.g. if Critic flags major issues, loop back to Analyst).

---

## 📊 Example Output

```
Query: "Should I be concerned about NVIDIA's valuation?"

## Research Report: NVIDIA Valuation Analysis

### Summary
NVIDIA trades at a forward P/E of ~35x, above the semiconductor sector median of 22x,
justified by its dominant AI infrastructure position but carrying meaningful multiple
compression risk if AI capex growth decelerates.

### Market Data
- Current Price: $XXX | 52W Range: $XXX–$XXX
- Forward P/E: 35x | Sector Median: 22x
- Revenue Growth (YoY): +122% | EPS Growth: +168%

### Analyst View
...

### Risk Flags (Critic)
...

### Conclusion
...
```

---

## 🛠️ Tech Stack

- **LangGraph** — stateful agent orchestration & workflow graph
- **AutoGen** — multi-agent collaboration framework
- **Anthropic Claude** — LLM backbone (claude-sonnet-4-20250514)
- **yfinance** — financial market data
- **DuckDuckGo Search** — web search tool
- **LangSmith** *(optional)* — tracing & evaluation

---

## 📄 License

MIT
