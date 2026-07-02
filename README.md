# ⚖️ Lex Verify

> AI-powered Legal Research & Verification Assistant

Lex Verify is an AI-powered legal assistant that helps users perform legal research, verify case citations, analyze uploaded legal documents, summarize judgments, and answer statutory questions using Retrieval-Augmented Generation (RAG), Google Gemini, CourtListener, and Groq.

---

# Features

## 📚 Legal Question Answering
- Answer legal queries using Indian legal knowledge.
- Context-aware conversations with conversation history.
- Detailed legal analysis instead of short chatbot responses.
- Professional legal advisor tone.

---

## 📄 Document Analysis

Upload legal documents such as:

- PDF
- DOC / DOCX
- TXT

The assistant can:

- Summarize documents
- Explain legal clauses
- Answer questions about uploaded documents
- Identify important legal provisions

---

## ⚖ Citation Verification

Verify whether a legal citation is:

- Authentic
- Hallucinated
- Misquoted
- Partially correct

Provides:

- Case information
- Court
- Year
- Holding
- Legal significance

---

## 🔍 CourtListener Integration

Searches CourtListener to retrieve real judicial opinions when available.

Used for:

- Citation verification
- Case lookup
- Legal precedent retrieval

---

## 🤖 Gemini AI Integration

Uses Google's Gemini models for:

- Legal reasoning
- Summarization
- Multi-turn conversations
- Vision support for uploaded documents/images

---

## ⚡ Groq Integration

Uses Groq inference for:

- Fast LLM responses
- Low latency generation
- Fallback inference

---

## 📂 Conversation History

- Multiple conversations
- Automatic local storage
- Recent consultation history
- Delete consultations

---

## 📎 File Attachments

Supports:

- PDF
- Images
- DOC/DOCX
- TXT
- CSV
- XLS/XLSX

---

## 🧠 RAG Pipeline

Retrieves relevant legal context before generation to improve:

- Accuracy
- Hallucination resistance
- Citation grounding

---

## 🏛 Professional Legal Responses

Responses include:

- Structured headings
- Bullet points
- Case explanations
- Legal reasoning
- Practical implications
- Markdown formatting

---

## Trust Indicators

Every response can include:

- 🟢 Verified
- 🟡 Use with Caution
- 🔴 Low Confidence

---

# Tech Stack

## Frontend

- React
- Vite
- React Markdown
- CSS

## Backend

- FastAPI
- Python
- Google Gemini
- Groq
- CourtListener API

---

# Project Structure

```
Lex-Verify/
│
├── backend/
│   ├── api/
│   ├── rag/
│   ├── prompts/
│   ├── gemini_api_keys.txt
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
└── README.md
```

---

# Installation

## 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/Lex-Verify.git

cd Lex-Verify
```

---

# Backend Setup

## Create Virtual Environment

Windows

```bash
python -m venv venv
```

Activate

```bash
venv\Scripts\activate
```

Linux / Mac

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Configure API Keys

Lex Verify requires three APIs.

---

## 1. Google Gemini

Obtain an API key from

https://aistudio.google.com/app/apikey

Open

```
backend/gemini_api_keys.txt
```

Paste your key.

Example

```
AIzaSyxxxxxxxxxxxxxxxxxxxxxxxx
```

If using multiple keys, place one key per line.

Example

```
AIza...
AIza...
AIza...
```

---

## 2. CourtListener

Create an account

https://www.courtlistener.com/

Generate an API Token from your account settings.

Create or edit your environment configuration (for example, a `.env` file if your project uses one) and add:

```
COURTLISTENER_API_KEY=your_api_key_here
```

---

## 3. Groq

Create an account

https://console.groq.com/keys

Generate an API Key.

Add it to your environment configuration:

```
GROQ_API_KEY=your_api_key_here
```

---

# Start Backend

```bash
uvicorn main:app --reload
```

Backend runs on

```
http://localhost:8000
```

---

# Frontend Setup

Navigate to frontend

```bash
cd frontend
```

Install packages

```bash
npm install
```

---

Create a `.env` file

```
VITE_API_BASE_URL=http://localhost:8000
```

---

Start frontend

```bash
npm run dev
```

Frontend will be available at

```
http://localhost:5173
```

---

# Supported File Types

- PDF
- Images
- DOC
- DOCX
- TXT
- CSV
- XLS
- XLSX

Maximum upload size depends on backend configuration.

---

# Example Questions

- Explain the Vishaka Guidelines.
- Verify citation AIR 1997 SC 3011.
- Summarize this judgment.
- Does this contract contain an indemnity clause?
- What is Section 498A IPC?
- Explain the legal significance of Kesavananda Bharati.
- Is this legal citation authentic?

---

# Security

- Conversations remain within the current browser session unless saved locally.
- Uploaded files are processed only for generating responses.
- API keys should never be committed to Git.

---

# Future Improvements

- eCourts integration
- PDF citation highlighting
- Legal timeline generation
- AI-generated case briefs
- Multi-jurisdiction support
- Voice interaction
- Authentication
- Cloud deployment

---

# License

This project is intended for educational and research purposes.

It does **not** constitute legal advice. Always consult a qualified legal professional for case-specific guidance.