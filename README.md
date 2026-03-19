# AI-based Internship Recommendation System

## Overview
This project now behaves as a career intelligence platform with:
- robust resume skill extraction + normalization (`node js` -> `Node.js`, `reactjs` -> `React`, `ml` -> `Machine Learning`)
- semantic skill matching using `sentence-transformers` (`all-MiniLM-L6-v2`)
- hybrid domain intelligence scoring
  - `Final Domain Score = (Keyword Match * 0.5) + (Embedding Similarity * 0.3) + (Market Demand * 0.2)`
- skill gap analysis and internship readiness summary
- modern colorful UI + professional PDF reports
- automated internship links (LinkedIn, Internshala, Indeed)

## Requirements
- Python 3.9+

Install:
```bash
pip install -r requirements.txt
```

## Run
```bash
python src/app.py
```

Then open: http://127.0.0.1:5000
