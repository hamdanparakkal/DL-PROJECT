# ⚡ ResumeIQ — AI-Powered Resume Skill Extractor & Job Matcher

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-ff4b4b?style=flat-square&logo=streamlit)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?style=flat-square&logo=huggingface)
![BERT](https://img.shields.io/badge/Model-BERT--NER-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

> A deep learning-powered resume analyzer that extracts skills from resumes using a fine-tuned BERT NER model, matches them against weighted job descriptions, and ranks candidates with an interactive dashboard.

---

## 📸 Preview

> Upload resumes → Enter job skills with weights → Get ranked candidates with scores, skill tags, bar chart, and inline PDF viewer.

---

## 🚀 Features

- 🧠 **BERT-based NER Model** — Fine-tuned `bert-base-uncased` for skill extraction from resume text
- 📄 **Multi-Resume Upload** — Analyze up to 5 resumes simultaneously
- 🎯 **Weighted Job Skill Matching** — Set priority weights (40 / 30 / 10 pts) per skill
- 📊 **Proportional Scoring** — Score scales to 100 based on skills entered, not a fixed total
- 🏅 **Candidate Ranking** — Interactive vertical bar chart with medal rankings
- 👤 **Name Extraction** — Automatically detects candidate name from resume
- 👁 **Inline PDF Viewer** — View full resume inside the app with a download button
- 🎨 **Stylish Dark UI** — Glassmorphism design with gradient accents

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| NER Model | BERT (`bert-base-uncased`) fine-tuned |
| PDF Extraction | pdfplumber |
| Visualization | Plotly |
| Training Framework | HuggingFace Transformers |
| Dataset | Custom NER dataset (`train.json`) |
| Language | Python 3.10 |

---

## 📁 Project Structure

```
DL/
├── app.py                  # Main Streamlit application
├── resume_model/           # Saved fine-tuned BERT NER model
│   ├── config.json
│   ├── tokenizer_config.json
│   ├── vocab.txt
│   └── pytorch_model.bin
├── train.json              # NER training dataset
├── sample.json             # Sample dataset
├── dataset-metadata.json   # Dataset metadata
├── venv/                   # Virtual environment
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/resumeiq.git
cd resumeiq
```

### 2. Create and activate virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install streamlit transformers pdfplumber plotly torch
```

### 4. Run the app
```bash
streamlit run app.py
```

Then open your browser at `http://localhost:8501`

---

## 🧠 How It Works

### Step 1 — PDF Text Extraction
`pdfplumber` extracts raw text from uploaded PDF resumes. This works on digitally created PDFs (not scanned images).

### Step 2 — Skill Extraction (BERT NER)
The fine-tuned BERT model performs **Named Entity Recognition** on the resume text, identifying tokens labeled as `B-SKILL` and `I-SKILL`. Extracted tokens are reconstructed into full skill phrases and filtered against a curated `valid_skills` list using regex word-boundary matching.

### Step 3 — Job Skill Matching
Job skills entered by the user are matched against resume skills using regex. Each skill has a weight:
- **Skill 1** → 40 points
- **Skill 2** → 30 points  
- **Additional skills** → 10 points each

### Step 4 — Proportional Scoring
The final score is scaled proportionally to 100 based on total possible points from entered skills:

```
final_score = (matched_points / total_possible_points) × 100
```

This ensures that entering 1 skill and matching it always gives 100, not just 40.

### Step 5 — Ranking & Visualization
Candidates are sorted by score and displayed in a Plotly vertical bar chart with medal rankings (🥇🥈🥉), followed by detailed skill cards and an inline PDF viewer.

---

## 🎯 Usage Guide

1. **Upload Resumes** — Upload 1 to 5 PDF resumes
2. **Enter Job Skills** — Type the most important skill in Skill 1 (40 pts), second most important in Skill 2 (30 pts)
3. **Add More Skills** — Click ➕ to add more skills at 10 pts each
4. **Click Analyze** — View rankings, matched skills, scores, and resume previews

---

## 🏋️ Model Training (Google Colab)

The BERT NER model was trained on a custom JSON dataset with the following pipeline:

```python
# Dataset format (train.json)
[
  {
    "text": "I know Python, Machine Learning and SQL",
    "annotations": [[8, 14, "SKILL"], [16, 32, "SKILL"], [37, 40, "SKILL"]]
  }
]
```

Training used HuggingFace `Trainer` with:
- Base model: `bert-base-uncased`
- Task: Token Classification (NER)
- Labels: `B-SKILL`, `I-SKILL`, `O`
- Epochs: 2
- Batch size: 4

After training, the model was saved with:
```python
model.save_pretrained("resume_model")
tokenizer.save_pretrained("resume_model")
```

---

## 📦 Dependencies

```
streamlit
transformers
torch
pdfplumber
plotly
datasets
seqeval
```

Install all at once:
```bash
pip install streamlit transformers torch pdfplumber plotly datasets seqeval
```

---

## 🔮 Future Improvements

- [ ] OCR support for scanned PDF resumes
- [ ] Expand `valid_skills` list dynamically from job description
- [ ] Export results as PDF report
- [ ] Add cover letter analysis
- [ ] Deploy on Streamlit Cloud

---

## 👨‍💻 Author

Made with ❤️ as a Deep Learning project.

Feel free to fork, star ⭐, and contribute!

---

## 📄 License

This project is licensed under the MIT License.
