# Track B — Quality & Hygiene Scorer

A Streamlit application that scores K-12 questions using the **Track B Quality & Hygiene rubric** for Indian education. The app provides deterministic scoring with OpenAI-powered analysis and comprehensive reporting.

## Features

### 📊 Track B Scoring Dimensions (1-3 scale)
1. **Vocabulary**: Token length + advanced terms analysis
2. **Spelling & Grammar**: Typo detection, grammar validation
3. **Punctuation & Capitalisation**: Proper formatting checks
4. **Readability & Layout**: Word count and sentence structure
5. **Positive Phrasing**: Negative language detection
6. **Cultural Familiarity**: India-specific vs alien cultural references

### 🎯 Analysis Modes
- **Single Chapter**: Process one chapter at a time
- **Complete Analysis**: Process entire QC sheet with all chapters

### 📁 Input Requirements
1. **Excel QC File**: Must contain columns for Chapter, Stage, Node ID, and EOL
2. **JSON Files**: Individual node JSON files containing question arrays

### 📊 Output Formats
- **Excel Report**: Multi-sheet workbook (Questions, Nodes, Stages)
- **CSV Export**: Tab-separated for easy Excel import
- **Markdown Report**: Structured analysis report
- **RunReport.json**: QA validation and configuration

## Quick Start

### 1. Installation
```bash
# Clone or download this folder
cd TrackB-Quality-Scorer

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the App
```bash
streamlit run app.py
```

### 3. Setup OpenAI (Optional but Recommended)
- Get an OpenAI API key from https://platform.openai.com/
- Enter it in the sidebar OR set environment variable:
  ```bash
  set OPENAI_API_KEY=sk-...  # Windows
  export OPENAI_API_KEY=sk-...  # Mac/Linux
  ```

## Usage Guide

### Step 1: Upload Files
1. **QC Excel File**: Upload your curriculum mapping file
2. **Node JSONs**: Upload individual JSON files or a ZIP containing them

### Step 2: Choose Analysis Mode
- **Single Chapter**: Select specific chapter to analyze
- **Complete Analysis**: Process all chapters (recommended for full reports)

### Step 3: Review Results
- View summary tables in the app
- Download Excel reports for detailed analysis
- Copy tab-separated data for direct Excel import
- Review Markdown reports for structured insights

## Track B Scoring Logic

### Vocabulary Scoring
- **3**: Average ≤6 chars & advanced terms ≤1
- **2**: Average ≤8 chars OR advanced terms ≤3  
- **1**: Longer words or many advanced terms

### Spelling & Grammar
- **3**: No issues detected
- **2**: One issue found
- **1**: Multiple issues found

### Punctuation & Capitalisation  
- **3**: Proper start/end, no excessive punctuation
- **2**: One formatting issue
- **1**: Multiple formatting issues

### Readability & Layout
- **3**: Word count ≤12 OR (≤18 words + avg sentence ≤10)
- **2**: Word count 13-25
- **1**: Word count >25

### Positive Phrasing
- **3**: No negative words
- **2**: One negative word
- **1**: Multiple negative words

### Cultural Familiarity (Non-Punitive)
- **1**: Explicit alien cultural references (dollar, baseball, etc.)
- **2**: Culture required but missing India cues
- **3**: India cues present OR culture not required

## Configuration

The app uses deterministic scoring rules defined in the `CONFIG` dictionary:

```python
CONFIG = {
    "vocabulary": {
        "advanced_terms": ["algorithm", "processor", "database", ...],
        "whitelist": ["mouse", "keyboard", "monitor", ...]
    },
    "cultural": {
        "india_cues": ["rupee", "rs", "₹", "diwali", ...],
        "alien_cues": ["dollar", "$", "baseball", ...]
    }
    # ... more configuration
}
```

## Output Schema

### TrackB_Questions.csv
```
chapter, stage, node_id, question_index, question_text, format_norm, 
options_norm_count, B_Vocabulary, B_Spelling, B_Punctuation, 
B_Readability, B_Positive, B_Cultural, B_Total, flags_json
```

### TrackB_Nodes.csv  
```
node_id, stage, Num_Qs, Vocabulary, Spelling, Punctuation, 
Readability, Positive, Cultural, Total_mean, pct_punct_issue, 
pct_negative, pct_over_wload, pct_alien, Comment
```

### TrackB_Stages.csv
```
stage, Num_Qs, Vocabulary, Spelling, Punctuation, Readability, 
Positive, Cultural, Total_mean, Comment  
```

## Troubleshooting

### Common Issues
1. **Missing columns**: Ensure Excel has Chapter, Stage, Node ID, EOL columns
2. **No JSON files found**: Check node ID naming matches between Excel and JSON files
3. **OpenAI timeout**: Large batches may timeout; app will fallback to deterministic scoring
4. **Memory issues**: Process chapters individually for very large datasets

### Performance Tips
- Use **Complete Analysis** for best performance (parallel processing)
- Smaller JSON files process faster than large ones
- OpenAI scoring is more accurate but slower than deterministic fallback

## Technical Details

### AI Integration
- **Primary**: OpenAI GPT-4o with structured prompts
- **Fallback**: Deterministic heuristic scoring
- **Caching**: File-based caching prevents re-scoring same content
- **Reliability**: Retry logic with exponential backoff

### Data Processing
- **Parallel Processing**: Multiple nodes processed simultaneously
- **Error Handling**: Graceful degradation when files are missing/corrupted
- **Memory Efficient**: Streaming processing for large datasets

## Support

For issues or questions:
1. Check the console output for detailed error messages
2. Verify your input file formats match the requirements
3. Try processing a small subset first to validate setup
4. Use deterministic scoring if OpenAI issues persist

---

**Track B Quality & Hygiene Scorer** - Deterministic quality assessment for Indian K-12 education content.
