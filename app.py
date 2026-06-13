import os
import json
import re
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from google import genai
from google.genai import types
import pypdf
import docx

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB

GEMINI_MODEL = os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')
client = genai.Client(
    api_key=os.environ.get(
        'GEMINI_API_KEY',
        'AQ.Ab8RN6JeSMeL1hOo7S-MkcHNvwJK3YgPlSSTLdT4DSNpmcz7tA'
    )
)

ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text_from_pdf(filepath):
    text = ""
    try:
        reader = pypdf.PdfReader(filepath)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    except Exception as e:
        print(f"PDF extraction error: {e}")
    return text


def extract_text_from_docx(filepath):
    try:
        doc = docx.Document(filepath)
        return "\n".join([para.text for para in doc.paragraphs])
    except Exception as e:
        print(f"DOCX extraction error: {e}")
        return ""


def extract_text_from_txt(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception as e:
        print(f"TXT extraction error: {e}")
        return ""


def extract_resume_text(filepath, filename):
    ext = filename.rsplit('.', 1)[1].lower()
    if ext == 'pdf':
        return extract_text_from_pdf(filepath)
    elif ext == 'docx':
        return extract_text_from_docx(filepath)
    elif ext == 'txt':
        return extract_text_from_txt(filepath)
    return ""


ANALYSIS_PROMPT = """You are an expert resume analyzer and career coach (ATS + HR perspective combined).

Analyze the following resume text and return ONLY a valid JSON object. Do NOT include any markdown formatting, code blocks, explanations, or extra text. Just the raw JSON.

The JSON must have this EXACT structure:

{
  "overall_score": 0,
  "ats_score": 0,
  "summary": "",
  "candidate_info": {
    "name": "",
    "email": "",
    "phone": "",
    "years_experience": "",
    "primary_role": ""
  },
  "skills_extracted": {
    "technical_skills": [],
    "soft_skills": [],
    "tools_technologies": []
  },
  "section_scores": {
    "contact_info": 0,
    "summary_objective": 0,
    "work_experience": 0,
    "education": 0,
    "skills_section": 0,
    "formatting_layout": 0,
    "keywords_ats": 0
  },
  "strengths": [],
  "improvements": [],
  "gaps_checklist": [],
  "missing_keywords": [],
  "action_verbs_used": [],
  "weak_phrases_found": []
}

For improvements array, each item must have: area, issue, suggestion, priority (High/Medium/Low)

For gaps_checklist array, each item must have: item, present (true/false), recommendation

Check these items in gaps_checklist:
- Quantified achievements (numbers, %, metrics)
- Professional summary/objective
- Action verbs in bullet points
- Consistent formatting/dates
- Relevant keywords for target role
- Contact information complete
- Education details complete
- Skills section present
- No spelling/grammar issues
- Appropriate length (1-2 pages worth of content)

Resume Text:
---
__RESUME_TEXT__
---

Return ONLY valid JSON. No other text.

IMPORTANT: Read the resume carefully and fill every field with real values from the resume.
- candidate_info.name must be the person's full name (not empty)
- candidate_info.email and phone must be extracted if present
- candidate_info.years_experience must reflect actual experience mentioned
- candidate_info.primary_role must be their job title or target role
- skills_extracted must list skills actually found in the resume
- overall_score and ats_score must be realistic numbers between 1-100 based on resume quality
- summary must be a 2-3 sentence overview of this specific candidate"""


def clean_json_response(raw_text):
    """Clean and extract JSON from AI response"""
    # Remove markdown code blocks
    raw_text = re.sub(r'```json\s*', '', raw_text)
    raw_text = re.sub(r'```\s*', '', raw_text)
    
    # Find first { and last }
    start = raw_text.find('{')
    end = raw_text.rfind('}')
    
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in response")
    
    json_text = raw_text[start:end + 1]
    
    # Remove any trailing commas before closing braces/brackets
    json_text = re.sub(r',\s*}', '}', json_text)
    json_text = re.sub(r',\s*\]', ']', json_text)
    
    return json_text


def extract_basic_info_from_text(resume_text):
    """Extract contact info and skills locally as fallback/enrichment."""
    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]
    text = resume_text

    email_match = re.search(
        r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text
    )
    phone_match = re.search(
        r'(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3,4}[\s-]?\d{3,4}(?:[\s-]?\d{2,4})?',
        text
    )

    name = ""
    skip_prefixes = (
        'email', 'phone', 'mobile', 'address', 'linkedin', 'github',
        'resume', 'curriculum', 'cv', 'objective', 'summary', 'experience',
        'education', 'skills', 'www.', 'http'
    )
    for line in lines[:8]:
        lower = line.lower()
        if '@' in line or re.search(r'\d{3,}', line):
            continue
        if any(lower.startswith(p) for p in skip_prefixes):
            continue
        if 2 <= len(line.split()) <= 5 and len(line) < 60:
            if re.match(r'^[A-Za-z][A-Za-z\s.\'-]+$', line):
                name = line
                break

    exp_match = re.search(
        r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp\.?)',
        text, re.I
    )
    years_experience = f"{exp_match.group(1)} years" if exp_match else ""

    role = ""
    role_patterns = [
        r'([A-Za-z /&-]{3,50}(?:Engineer|Developer|Designer|Manager|Analyst|Consultant|Architect|Intern|Lead|Specialist))\s+with\s+\d+',
        r'(?:^|\n)\s*([A-Za-z /&-]{3,50}(?:Engineer|Developer|Designer|Manager|Analyst|Consultant|Architect|Intern|Lead|Specialist))\s*(?:\n|$)',
        r'(?:position|role|title)\s*[:\-]\s*(.+)',
    ]
    for pattern in role_patterns:
        role_match = re.search(pattern, text, re.I)
        if role_match:
            role = role_match.group(1).strip()
            break

    skills = []
    skills_section = re.search(
        r'(?:skills|technical skills|technologies|tools)\s*[:\-]?\s*(.+?)(?:\n\n|\n[A-Z][a-z]+(?:\s|$)|$)',
        text, re.I | re.S
    )
    if skills_section:
        raw = skills_section.group(1).replace('\n', ', ')
        skills = [
            s.strip() for s in re.split(r'[,;|•·]', raw)
            if s.strip() and len(s.strip()) < 40
        ][:20]

    return {
        "name": name,
        "email": email_match.group(0) if email_match else "",
        "phone": phone_match.group(0).strip() if phone_match else "",
        "years_experience": years_experience,
        "primary_role": role,
        "technical_skills": skills,
    }


def merge_with_extracted_info(data, resume_text):
    """Fill empty AI fields using locally parsed resume data."""
    extracted = extract_basic_info_from_text(resume_text)
    candidate = data.setdefault("candidate_info", {})

    for field in ("name", "email", "phone", "years_experience", "primary_role"):
        current = str(candidate.get(field, "") or "").strip()
        if not current or current.lower() in ("not found", "not specified", "n/a"):
            if extracted.get(field):
                candidate[field] = extracted[field]

    skills = data.setdefault("skills_extracted", {})
    if not skills.get("technical_skills") and extracted.get("technical_skills"):
        skills["technical_skills"] = extracted["technical_skills"]

    return data


def build_local_analysis(resume_text, error_msg=None):
    """Fallback analysis when AI is unavailable."""
    extracted = extract_basic_info_from_text(resume_text)
    word_count = len(resume_text.split())
    has_email = bool(extracted["email"])
    has_phone = bool(extracted["phone"])
    has_skills = bool(extracted["technical_skills"])
    has_experience = bool(re.search(r'experience|work history|employment', resume_text, re.I))

    score = 30
    if extracted["name"]:
        score += 10
    if has_email:
        score += 10
    if has_phone:
        score += 5
    if has_experience:
        score += 15
    if has_skills:
        score += 15
    if word_count > 150:
        score += 10
    if re.search(r'\d+%|\d+\+|\$\d', resume_text):
        score += 5
    score = min(score, 85)

    summary = "Resume analyzed using local parsing."
    if extracted["name"]:
        summary = (
            f"{extracted['name']} appears to be a "
            f"{extracted['primary_role'] or 'professional'} "
            f"with {extracted['years_experience'] or 'relevant'} experience."
        )
    if error_msg:
        summary += f" (AI analysis unavailable: {error_msg})"

    return {
        "overall_score": score,
        "ats_score": max(score - 5, 20),
        "summary": summary,
        "candidate_info": {
            "name": extracted["name"] or "Not found",
            "email": extracted["email"] or "Not found",
            "phone": extracted["phone"] or "Not found",
            "years_experience": extracted["years_experience"] or "Not specified",
            "primary_role": extracted["primary_role"] or "Not specified",
        },
        "skills_extracted": {
            "technical_skills": extracted["technical_skills"],
            "soft_skills": [],
            "tools_technologies": [],
        },
        "section_scores": {
            "contact_info": 70 if has_email and has_phone else 40,
            "summary_objective": 50,
            "work_experience": 60 if has_experience else 20,
            "education": 50 if re.search(r'education|degree|university|b\.?tech|b\.?sc', resume_text, re.I) else 20,
            "skills_section": 70 if has_skills else 20,
            "formatting_layout": 60,
            "keywords_ats": 55,
        },
        "strengths": [
            s for s in [
                "Contact email found" if has_email else None,
                "Phone number listed" if has_phone else None,
                "Skills section detected" if has_skills else None,
                "Work experience section present" if has_experience else None,
            ] if s
        ],
        "improvements": [
            {
                "area": "Quantified achievements",
                "issue": "Limited metrics detected" if not re.search(r'\d+%|\d+\+', resume_text) else "Add more metrics",
                "suggestion": "Add numbers, percentages, and measurable results to bullet points",
                "priority": "High",
            }
        ],
        "gaps_checklist": get_error_response("")["gaps_checklist"],
        "missing_keywords": [],
        "action_verbs_used": [],
        "weak_phrases_found": [],
    }


def analyze_resume_with_ai(resume_text):
    prompt = ANALYSIS_PROMPT.replace(
        "__RESUME_TEXT__", resume_text[:15000]  # Limit text length
    )
    
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        
        raw_text = response.text
        if not raw_text or not raw_text.strip():
            raise ValueError("Empty response from AI model")
        
        print("\n===== RAW RESPONSE =====")
        print(raw_text[:500])
        print("========================\n")
        
        json_text = clean_json_response(raw_text)
        data = json.loads(json_text)
        
        default_data = {
            "overall_score": 0,
            "ats_score": 0,
            "summary": "",
            "candidate_info": {
                "name": "Not found",
                "email": "Not found",
                "phone": "Not found",
                "years_experience": "Not specified",
                "primary_role": "Not specified"
            },
            "skills_extracted": {
                "technical_skills": [],
                "soft_skills": [],
                "tools_technologies": []
            },
            "section_scores": {
                "contact_info": 0,
                "summary_objective": 0,
                "work_experience": 0,
                "education": 0,
                "skills_section": 0,
                "formatting_layout": 0,
                "keywords_ats": 0
            },
            "strengths": [],
            "improvements": [],
            "gaps_checklist": [],
            "missing_keywords": [],
            "action_verbs_used": [],
            "weak_phrases_found": []
        }
        
        # Merge with defaults
        for key, default_value in default_data.items():
            if key not in data:
                data[key] = default_value
            elif isinstance(default_value, dict) and isinstance(data[key], dict):
                for subkey, subdefault in default_value.items():
                    if subkey not in data[key]:
                        data[key][subkey] = subdefault
        
        return merge_with_extracted_info(data, resume_text)
        
    except json.JSONDecodeError as e:
        print(f"JSON Parse Error: {e}")
        print(f"Failed JSON text: {json_text if 'json_text' in locals() else 'N/A'}")
        data = build_local_analysis(resume_text, f"JSON parse error: {e}")
        return merge_with_extracted_info(data, resume_text)
    except Exception as e:
        print(f"Analysis Error: {e}")
        data = build_local_analysis(resume_text, str(e))
        return merge_with_extracted_info(data, resume_text)


def get_error_response(error_msg):
    """Return default error response"""
    return {
        "overall_score": 0,
        "ats_score": 0,
        "summary": f"Analysis encountered an issue: {error_msg}. Please try again with a clearer resume format.",
        "candidate_info": {
            "name": "Not found",
            "email": "Not found", 
            "phone": "Not found",
            "years_experience": "Not specified",
            "primary_role": "Not specified"
        },
        "skills_extracted": {
            "technical_skills": [],
            "soft_skills": [],
            "tools_technologies": []
        },
        "section_scores": {
            "contact_info": 0,
            "summary_objective": 0,
            "work_experience": 0,
            "education": 0,
            "skills_section": 0,
            "formatting_layout": 0,
            "keywords_ats": 0
        },
        "strengths": [],
        "improvements": [],
        "gaps_checklist": [
            {"item": "Quantified achievements", "present": False, "recommendation": "Add numbers and metrics"},
            {"item": "Professional summary", "present": False, "recommendation": "Add a professional summary"},
            {"item": "Action verbs", "present": False, "recommendation": "Start bullet points with action verbs"},
            {"item": "Consistent formatting", "present": False, "recommendation": "Ensure consistent date formats"},
            {"item": "Relevant keywords", "present": False, "recommendation": "Add industry keywords"},
            {"item": "Contact information", "present": False, "recommendation": "Ensure all contact info is present"},
            {"item": "Education details", "present": False, "recommendation": "Complete education section"},
            {"item": "Skills section", "present": False, "recommendation": "Add a skills section"},
            {"item": "No spelling errors", "present": False, "recommendation": "Proofread for errors"},
            {"item": "Appropriate length", "present": False, "recommendation": "Keep to 1-2 pages"}
        ],
        "missing_keywords": [],
        "action_verbs_used": [],
        "weak_phrases_found": []
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'resume' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['resume']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Use PDF, DOCX, or TXT"}), 400
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    try:
        resume_text = extract_resume_text(filepath, filename)
        
        if not resume_text or not resume_text.strip():
            return jsonify({"error": "Could not extract text from file. Please ensure the file contains readable text."}), 400
        
        result = analyze_resume_with_ai(resume_text)
        return jsonify(result)
        
    except Exception as e:
        print(f"Analysis endpoint error: {e}")
        return jsonify({"error": str(e)}), 500
    
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route('/analyze-text', methods=['POST'])
def analyze_text():
    data = request.get_json()
    resume_text = data.get('text', '')
    
    if not resume_text or not resume_text.strip():
        return jsonify({"error": "No text provided"}), 400
    
    try:
        result = analyze_resume_with_ai(resume_text)
        return jsonify(result)
    except Exception as e:
        print(f"Text analysis error: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, port=5000)