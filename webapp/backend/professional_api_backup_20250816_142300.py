"""
Professional Resume Booster API
Enhanced FastAPI backend for production web application
Updated to use Enhanced ML Models V2.0 with Egyptian market intelligence
"""

from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional, Union
import uvicorn
import os
import json
import io
import PyPDF2
import docx
from datetime import datetime
import re
import logging
from pathlib import Path
import sys

# Add project root to path for model imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import enhanced models V2
try:
    from enhanced_ml_models_v2 import (
        get_model_manager, 
        analyze_resume, 
        predict_salary, 
        match_jobs,
        ModelManager
    )
    logger.info("Enhanced ML Models V2.0 imported successfully")
except ImportError as e:
    logger.error(f"Failed to import enhanced models V2: {e}")
    # Fallback to original models if V2 not available
    try:
        from enhanced_ml_models import EnhancedATSScorer, EnhancedSalaryPredictor, EnhancedJobMatcher
        logger.info("Fallback to original enhanced models")
    except ImportError:
        logger.error("No ML models available!")
        raise

# Initialize FastAPI app
app = FastAPI(
    title="Resume Booster Professional API V2.0",
    description="AI-powered resume analysis platform for Egyptian developers with enhanced market intelligence",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (frontend)
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

# Initialize model manager
model_manager = None
try:
    if 'get_model_manager' in globals():
        model_manager = get_model_manager()
        logger.info("Enhanced ML Models V2.0 loaded successfully")
    else:
        # Fallback initialization
        logger.warning("Using fallback model initialization")
        model_manager = None
except Exception as e:
    logger.error(f"Failed to initialize model manager: {e}")
    model_manager = None

# Enhanced Pydantic models
class CVAnalysisRequest(BaseModel):
    cv_text: str = Field(..., description="CV text content")
    job_title: Optional[str] = Field(None, description="Target job title")
    experience_level: Optional[str] = Field("mid", description="junior, mid, senior")
    location: Optional[str] = Field("cairo", description="Job location")

class CVUploadResponse(BaseModel):
    status: str
    message: str
    cv_id: str
    extracted_text: str
    file_info: Dict[str, Any]

class AnalysisResponse(BaseModel):
    status: str
    cv_id: str
    timestamp: str
    ats_analysis: Dict[str, Any]
    salary_prediction: Dict[str, Any]
    job_matches: List[Dict[str, Any]]
    improvement_suggestions: List[str]
    overall_score: float
    grade: str

# Import enhanced models
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from enhanced_ml_models import EnhancedATSScorer, EnhancedSalaryPredictor, EnhancedJobMatcher
    print("✅ Enhanced ML models loaded successfully")
except ImportError as e:
    print(f"⚠️ Enhanced models not available: {e}")
    # Fallback to original models
    from enhanced_ml_models import EnhancedATSScorer, EnhancedSalaryPredictor, EnhancedJobMatcher

# Enhanced ML Models (legacy class for compatibility)
class ProfessionalATSScorer:
    def __init__(self):
        self.keywords = {
            'contact': ['email', 'phone', 'mobile', 'linkedin', 'github'],
            'experience': ['experience', 'work', 'employment', 'position', 'role'],
            'education': ['education', 'degree', 'university', 'college', 'certification'],
            'skills': ['skills', 'technologies', 'programming', 'languages'],
            'projects': ['projects', 'portfolio', 'github', 'application', 'system']
        }
        
    def analyze_cv_text(self, cv_text: str) -> Dict[str, Any]:
        """Analyze CV text and extract features"""
        cv_lower = cv_text.lower()
        
        # Extract features
        features = {
            'has_contact_info': self._check_contact_info(cv_text),
            'has_experience': self._check_section(cv_lower, 'experience'),
            'has_education': self._check_section(cv_lower, 'education'),
            'has_skills': self._check_section(cv_lower, 'skills'),
            'has_projects': self._check_section(cv_lower, 'projects'),
            'years_experience': self._extract_experience_years(cv_text),
            'skills': self._extract_skills(cv_text),
            'word_count': len(cv_text.split()),
            'sections_count': self._count_sections(cv_lower)
        }
        
        return features
    
    def _check_contact_info(self, cv_text: str) -> int:
        """Check if CV has contact information"""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        phone_pattern = r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        
        has_email = bool(re.search(email_pattern, cv_text))
        has_phone = bool(re.search(phone_pattern, cv_text))
        
        return 1 if (has_email or has_phone) else 0
    
    def _check_section(self, cv_lower: str, section: str) -> int:
        """Check if CV has a specific section"""
        keywords = self.keywords.get(section, [])
        return 1 if any(keyword in cv_lower for keyword in keywords) else 0
    
    def _extract_experience_years(self, cv_text: str) -> float:
        """Extract years of experience from CV"""
        patterns = [
            r'(\d+)\+?\s*years?\s*of\s*experience',
            r'(\d+)\+?\s*years?\s*experience',
            r'experience:\s*(\d+)\+?\s*years?',
            r'(\d+)\+?\s*yrs?\s*experience'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, cv_text.lower())
            if match:
                return float(match.group(1))
        
        # Fallback: estimate from work history
        job_count = len(re.findall(r'\b(position|role|job|work)\b', cv_text.lower()))
        return min(job_count * 1.5, 10.0)  # Cap at 10 years
    
    def _extract_skills(self, cv_text: str) -> List[str]:
        """Extract technical skills from CV"""
        common_skills = [
            'python', 'javascript', 'java', 'c++', 'c#', 'php', 'ruby', 'go', 'rust',
            'react', 'angular', 'vue', 'node.js', 'express', 'django', 'flask',
            'sql', 'mysql', 'postgresql', 'mongodb', 'redis',
            'aws', 'azure', 'docker', 'kubernetes', 'jenkins',
            'git', 'github', 'gitlab', 'html', 'css', 'sass',
            'machine learning', 'data science', 'tensorflow', 'pytorch'
        ]
        
        cv_lower = cv_text.lower()
        found_skills = [skill for skill in common_skills if skill in cv_lower]
        return found_skills[:15]  # Limit to 15 skills
    
    def _count_sections(self, cv_lower: str) -> int:
        """Count CV sections"""
        section_headers = [
            'summary', 'objective', 'experience', 'education', 'skills',
            'projects', 'certifications', 'achievements', 'languages'
        ]
        return sum(1 for header in section_headers if header in cv_lower)
    
    def score_cv(self, features: Dict[str, Any]) -> float:
        """Calculate ATS score based on features"""
        score = 0.0
        
        # Contact information (20 points)
        if features.get('has_contact_info', 0):
            score += 20
        
        # Essential sections (40 points total)
        if features.get('has_experience', 0):
            score += 15
        if features.get('has_education', 0):
            score += 10
        if features.get('has_skills', 0):
            score += 15
        
        # Experience years (20 points)
        exp_years = features.get('years_experience', 0)
        score += min(exp_years * 4, 20)
        
        # Skills count (10 points)
        skills_count = len(features.get('skills', []))
        score += min(skills_count * 2, 10)
        
        # Projects (5 points)
        if features.get('has_projects', 0):
            score += 5
        
        # Content quality (5 points)
        word_count = features.get('word_count', 0)
        if word_count > 200:
            score += 5
        
        return min(score, 100.0)
    
    def get_improvement_suggestions(self, features: Dict[str, Any]) -> List[str]:
        """Generate improvement suggestions"""
        suggestions = []
        
        if not features.get('has_contact_info', 0):
            suggestions.append("Add clear contact information (email, phone, LinkedIn)")
        
        if not features.get('has_experience', 0):
            suggestions.append("Include detailed work experience section")
        
        if not features.get('has_education', 0):
            suggestions.append("Add education background and certifications")
        
        if not features.get('has_skills', 0):
            suggestions.append("List technical skills and proficiency levels")
        
        if not features.get('has_projects', 0):
            suggestions.append("Include projects or portfolio section")
        
        if features.get('years_experience', 0) < 2:
            suggestions.append("Consider adding internships or freelance experience")
        
        skills_count = len(features.get('skills', []))
        if skills_count < 5:
            suggestions.append("Add more relevant technical skills")
        
        word_count = features.get('word_count', 0)
        if word_count < 200:
            suggestions.append("Expand CV content with more details")
        
        return suggestions

class ProfessionalSalaryPredictor:
    def __init__(self):
        self.base_salaries = {
            'junior': 18000,
            'mid': 25000,
            'senior': 35000
        }
        
        self.location_multipliers = {
            'cairo': 1.3,
            'alexandria': 1.1,
            'giza': 1.2,
            'new_cairo': 1.4,
            'smart_village': 1.5
        }
        
        self.skill_bonuses = {
            'python': 2000, 'javascript': 1500, 'react': 2000, 'node.js': 1800,
            'aws': 3000, 'docker': 2500, 'kubernetes': 3000, 'machine learning': 4000,
            'data science': 3500, 'sql': 1000, 'mongodb': 1500, 'postgresql': 1200
        }
    
    def predict_salary(self, features: Dict[str, Any], experience_level: str = 'mid', location: str = 'cairo') -> Dict[str, Any]:
        """Predict salary based on CV features"""
        # Base salary
        base_salary = self.base_salaries.get(experience_level.lower(), 25000)
        
        # Experience adjustment
        exp_years = features.get('years_experience', 0)
        if experience_level == 'junior':
            exp_adjustment = min(exp_years * 1000, 3000)
        elif experience_level == 'mid':
            exp_adjustment = min(exp_years * 1500, 8000)
        else:  # senior
            exp_adjustment = min(exp_years * 2000, 15000)
        
        # Skills bonus
        skills = features.get('skills', [])
        skills_bonus = sum(self.skill_bonuses.get(skill.lower(), 500) for skill in skills)
        skills_bonus = min(skills_bonus, 12000)  # Cap skills bonus
        
        # Location multiplier
        location_key = location.lower().replace(' ', '_')
        location_mult = self.location_multipliers.get(location_key, 1.0)
        
        # Calculate total salary
        total_salary = (base_salary + exp_adjustment + skills_bonus) * location_mult
        
        return {
            'predicted_salary': int(total_salary),
            'min_salary': int(total_salary * 0.85),
            'max_salary': int(total_salary * 1.15),
            'currency': 'EGP',
            'breakdown': {
                'base_salary': base_salary,
                'experience_adjustment': exp_adjustment,
                'skills_bonus': skills_bonus,
                'location_multiplier': location_mult,
                'experience_level': experience_level
            }
        }

class ProfessionalJobMatcher:
    def __init__(self):
        self.job_requirements = {
            'Frontend Developer': {
                'required_skills': ['javascript', 'html', 'css', 'react'],
                'preferred_skills': ['typescript', 'vue', 'angular', 'sass'],
                'min_experience': 1,
                'salary_range': (20000, 40000)
            },
            'Backend Developer': {
                'required_skills': ['python', 'sql', 'api'],
                'preferred_skills': ['django', 'flask', 'postgresql', 'mongodb'],
                'min_experience': 2,
                'salary_range': (25000, 50000)
            },
            'Full Stack Developer': {
                'required_skills': ['javascript', 'python', 'sql', 'react'],
                'preferred_skills': ['node.js', 'express', 'mongodb', 'aws'],
                'min_experience': 3,
                'salary_range': (30000, 60000)
            },
            'Data Scientist': {
                'required_skills': ['python', 'machine learning', 'sql'],
                'preferred_skills': ['tensorflow', 'pytorch', 'pandas', 'numpy'],
                'min_experience': 2,
                'salary_range': (35000, 70000)
            },
            'DevOps Engineer': {
                'required_skills': ['docker', 'kubernetes', 'aws'],
                'preferred_skills': ['jenkins', 'terraform', 'ansible', 'linux'],
                'min_experience': 3,
                'salary_range': (40000, 80000)
            },
            'Mobile Developer': {
                'required_skills': ['mobile', 'android', 'ios'],
                'preferred_skills': ['react native', 'flutter', 'swift', 'kotlin'],
                'min_experience': 2,
                'salary_range': (28000, 55000)
            }
        }
    
    def match_jobs(self, features: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Match CV to suitable job roles"""
        user_skills = [skill.lower() for skill in features.get('skills', [])]
        user_experience = features.get('years_experience', 0)
        
        matches = []
        
        for job_title, requirements in self.job_requirements.items():
            # Check required skills
            required_matches = sum(
                1 for req_skill in requirements['required_skills']
                if any(req_skill in user_skill or user_skill in req_skill for user_skill in user_skills)
            )
            
            # Check preferred skills
            preferred_matches = sum(
                1 for pref_skill in requirements['preferred_skills']
                if any(pref_skill in user_skill or user_skill in pref_skill for user_skill in user_skills)
            )
            
            # Calculate match percentage
            total_required = len(requirements['required_skills'])
            total_preferred = len(requirements['preferred_skills'])
            
            required_percentage = (required_matches / total_required) * 70
            preferred_percentage = (preferred_matches / total_preferred) * 30
            
            match_percentage = required_percentage + preferred_percentage
            
            # Experience check
            experience_fit = user_experience >= requirements['min_experience']
            
            if match_percentage >= 30:  # Minimum 30% match
                matches.append({
                    'job_title': job_title,
                    'match_percentage': round(match_percentage, 1),
                    'required_skills_match': f"{required_matches}/{total_required}",
                    'preferred_skills_match': f"{preferred_matches}/{total_preferred}",
                    'experience_fit': experience_fit,
                    'salary_range': requirements['salary_range'],
                    'min_experience_required': requirements['min_experience']
                })
        
        return sorted(matches, key=lambda x: x['match_percentage'], reverse=True)

# Initialize enhanced models
print("🚀 Initializing Enhanced ML Models...")
ats_scorer = EnhancedATSScorer()
salary_predictor = EnhancedSalaryPredictor()
job_matcher = EnhancedJobMatcher()
print("✅ Enhanced ML models initialized successfully!")

# Document processing utilities
def extract_text_from_pdf(file_content: bytes) -> str:
    """Extract text from PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        logger.error(f"PDF extraction error: {e}")
        return ""

def extract_text_from_docx(file_content: bytes) -> str:
    """Extract text from DOCX file"""
    try:
        doc = docx.Document(io.BytesIO(file_content))
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
        return text.strip()
    except Exception as e:
        logger.error(f"DOCX extraction error: {e}")
        return ""

# API Routes
@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main application"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Resume Booster - Professional</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            h1 { color: #2c3e50; text-align: center; margin-bottom: 30px; }
            .feature-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin: 30px 0; }
            .feature-card { background: #ecf0f1; padding: 20px; border-radius: 8px; text-align: center; }
            .feature-card h3 { color: #34495e; margin-bottom: 10px; }
            .btn { background: #3498db; color: white; padding: 12px 24px; border: none; border-radius: 6px; cursor: pointer; text-decoration: none; display: inline-block; margin: 10px; }
            .btn:hover { background: #2980b9; }
            .status { background: #2ecc71; color: white; padding: 10px; border-radius: 5px; text-align: center; margin: 20px 0; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🚀 Resume Booster Professional</h1>
            <div class="status">✅ AI-Powered Resume Analysis Platform - Ready for Use</div>
            
            <div class="feature-grid">
                <div class="feature-card">
                    <h3>🎯 ATS Scoring</h3>
                    <p>Get your resume scored by AI and receive improvement suggestions</p>
                </div>
                <div class="feature-card">
                    <h3>💰 Salary Prediction</h3>
                    <p>Discover your market value based on skills and experience</p>
                </div>
                <div class="feature-card">
                    <h3>🎯 Job Matching</h3>
                    <p>Find the best job roles that match your profile</p>
                </div>
                <div class="feature-card">
                    <h3>📝 CV Recommendations</h3>
                    <p>Get personalized suggestions to improve your resume</p>
                </div>
            </div>
            
            <div style="text-align: center; margin-top: 30px;">
                <a href="/api/docs" class="btn">📚 API Documentation</a>
                <a href="/upload" class="btn">📄 Upload Resume</a>
                <a href="/demo" class="btn">🧪 Try Demo</a>
            </div>
            
            <div style="text-align: center; margin-top: 30px; color: #7f8c8d;">
                <p>Professional Resume Analysis for Egyptian Developers</p>
                <p>Version 2.0.0 - Powered by AI</p>
            </div>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/upload", response_class=HTMLResponse)
async def upload_page():
    """Resume upload page"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Upload Resume - Resume Booster</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
            .container { max-width: 600px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .upload-area { border: 2px dashed #3498db; border-radius: 10px; padding: 40px; text-align: center; margin: 20px 0; background: #ecf0f1; }
            .upload-area:hover { background: #d5dbdb; }
            input[type="file"] { margin: 20px 0; }
            .btn { background: #3498db; color: white; padding: 12px 24px; border: none; border-radius: 6px; cursor: pointer; }
            .btn:hover { background: #2980b9; }
            .form-group { margin: 15px 0; }
            label { display: block; margin-bottom: 5px; font-weight: bold; }
            select, input { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 5px; box-sizing: border-box; }
            .result { margin-top: 30px; padding: 20px; background: #f8f9fa; border-radius: 5px; display: none; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📄 Upload Your Resume</h1>
            <p>Upload your resume in PDF or DOCX format for AI-powered analysis</p>
            
            <form id="uploadForm" enctype="multipart/form-data">
                <div class="upload-area" onclick="document.getElementById('fileInput').click()">
                    <p>📁 Click here to select your resume file</p>
                    <p style="color: #7f8c8d; font-size: 14px;">Supported formats: PDF, DOCX</p>
                    <input type="file" id="fileInput" name="file" accept=".pdf,.docx" style="display: none;" onchange="handleFileSelect(this)">
                </div>
                
                <div class="form-group">
                    <label for="jobTitle">Target Job Title (Optional):</label>
                    <input type="text" id="jobTitle" name="job_title" placeholder="e.g., Senior Frontend Developer">
                </div>
                
                <div class="form-group">
                    <label for="experienceLevel">Experience Level:</label>
                    <select id="experienceLevel" name="experience_level">
                        <option value="junior">Junior (0-2 years)</option>
                        <option value="mid" selected>Mid-level (2-5 years)</option>
                        <option value="senior">Senior (5+ years)</option>
                    </select>
                </div>
                
                <div class="form-group">
                    <label for="location">Location:</label>
                    <select id="location" name="location">
                        <option value="cairo" selected>Cairo</option>
                        <option value="alexandria">Alexandria</option>
                        <option value="giza">Giza</option>
                        <option value="new_cairo">New Cairo</option>
                        <option value="smart_village">Smart Village</option>
                    </select>
                </div>
                
                <button type="submit" class="btn">🚀 Analyze Resume</button>
            </form>
            
            <div id="result" class="result"></div>
            
            <div style="text-align: center; margin-top: 30px;">
                <a href="/" style="color: #3498db; text-decoration: none;">← Back to Home</a>
            </div>
        </div>
        
        <script>
            function handleFileSelect(input) {
                if (input.files.length > 0) {
                    document.querySelector('.upload-area p').textContent = '✅ ' + input.files[0].name + ' selected';
                }
            }
            
            document.getElementById('uploadForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const formData = new FormData();
                const fileInput = document.getElementById('fileInput');
                const jobTitle = document.getElementById('jobTitle').value;
                const experienceLevel = document.getElementById('experienceLevel').value;
                const location = document.getElementById('location').value;
                
                if (!fileInput.files[0]) {
                    alert('Please select a file first');
                    return;
                }
                
                formData.append('file', fileInput.files[0]);
                formData.append('job_title', jobTitle);
                formData.append('experience_level', experienceLevel);
                formData.append('location', location);
                
                try {
                    document.querySelector('.btn').textContent = '⏳ Analyzing...';
                    document.querySelector('.btn').disabled = true;
                    
                    const response = await fetch('/api/upload-cv', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const result = await response.json();
                    
                    if (result.status === 'success') {
                        // Now analyze the uploaded CV
                        const analysisResponse = await fetch('/api/analyze/comprehensive', {
                            method: 'POST',
                            headers: {
                                'Content-Type': 'application/json'
                            },
                            body: JSON.stringify({
                                cv_text: result.extracted_text,
                                job_title: jobTitle,
                                experience_level: experienceLevel,
                                location: location
                            })
                        });
                        
                        const analysis = await analysisResponse.json();
                        displayResults(analysis);
                    } else {
                        throw new Error(result.message);
                    }
                } catch (error) {
                    alert('Error: ' + error.message);
                } finally {
                    document.querySelector('.btn').textContent = '🚀 Analyze Resume';
                    document.querySelector('.btn').disabled = false;
                }
            });
            
            function displayResults(analysis) {
                const resultDiv = document.getElementById('result');
                const data = analysis.data;
                
                resultDiv.innerHTML = `
                    <h3>📊 Analysis Results</h3>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin: 20px 0;">
                        <div style="background: #e8f5e8; padding: 15px; border-radius: 5px;">
                            <h4>🎯 ATS Score</h4>
                            <div style="font-size: 24px; font-weight: bold; color: #27ae60;">${data.ats_analysis.ats_score}/100</div>
                            <div>Grade: ${data.ats_analysis.grade}</div>
                        </div>
                        <div style="background: #e8f4fd; padding: 15px; border-radius: 5px;">
                            <h4>💰 Salary Prediction</h4>
                            <div style="font-size: 18px; font-weight: bold; color: #3498db;">${data.salary_prediction.predicted_salary.toLocaleString()} EGP</div>
                            <div style="font-size: 12px; color: #7f8c8d;">Range: ${data.salary_prediction.min_salary.toLocaleString()} - ${data.salary_prediction.max_salary.toLocaleString()} EGP</div>
                        </div>
                    </div>
                    
                    ${data.job_matches.length > 0 ? `
                    <h4>🎯 Top Job Matches</h4>
                    <ul>
                        ${data.job_matches.slice(0, 3).map(job => `
                            <li><strong>${job.job_title}</strong> - ${job.match_percentage}% match</li>
                        `).join('')}
                    </ul>
                    ` : ''}
                    
                    ${data.improvement_suggestions.length > 0 ? `
                    <h4>📝 Improvement Suggestions</h4>
                    <ul>
                        ${data.improvement_suggestions.slice(0, 5).map(suggestion => `
                            <li>${suggestion}</li>
                        `).join('')}
                    </ul>
                    ` : ''}
                `;
                
                resultDiv.style.display = 'block';
                resultDiv.scrollIntoView({ behavior: 'smooth' });
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/demo", response_class=HTMLResponse)
async def demo_page():
    """Interactive demo page"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Demo - Resume Booster</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .demo-buttons { display: flex; gap: 10px; margin: 20px 0; flex-wrap: wrap; }
            .btn { background: #3498db; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
            .btn:hover { background: #2980b9; }
            .btn.secondary { background: #95a5a6; }
            .result { margin-top: 20px; padding: 20px; background: #f8f9fa; border-radius: 5px; display: none; }
            .cv-sample { background: #ecf0f1; padding: 15px; margin: 10px 0; border-radius: 5px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🧪 Interactive Demo</h1>
            <p>Try our AI-powered resume analysis with sample CVs</p>
            
            <div class="demo-buttons">
                <button class="btn" onclick="testSampleCV('good')">🌟 Test Good CV</button>
                <button class="btn" onclick="testSampleCV('poor')">⚠️ Test Poor CV</button>
                <button class="btn secondary" onclick="showSampleData()">📄 View Sample Data</button>
            </div>
            
            <div id="result" class="result"></div>
            
            <div style="text-align: center; margin-top: 30px;">
                <a href="/" style="color: #3498db; text-decoration: none;">← Back to Home</a>
            </div>
        </div>
        
        <script>
            async function testSampleCV(type) {
                try {
                    document.getElementById('result').style.display = 'none';
                    
                    // Get sample data
                    const sampleResponse = await fetch('/api/demo/sample-data');
                    const sampleData = await sampleResponse.json();
                    
                    const cvData = type === 'good' ? sampleData.data.good_cv : sampleData.data.poor_cv;
                    
                    // Convert CV data to text format for analysis
                    const cvText = `
                        Contact Information: ${cvData.has_contact_info ? 'Available' : 'Missing'}
                        Experience: ${cvData.years_experience} years
                        Skills: ${cvData.skills.join(', ')}
                        Location: ${cvData.location}
                        Education: ${cvData.has_education ? 'Completed' : 'Not specified'}
                        Work Experience: ${cvData.has_experience ? 'Available' : 'Missing'}
                    `;
                    
                    // Analyze the CV
                    const response = await fetch('/api/analyze/comprehensive', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json'
                        },
                        body: JSON.stringify({
                            cv_text: cvText,
                            experience_level: cvData.years_experience > 2 ? 'mid' : 'junior',
                            location: cvData.location
                        })
                    });
                    
                    const result = await response.json();
                    displayDemoResults(result, type);
                    
                } catch (error) {
                    alert('Error: ' + error.message);
                }
            }
            
            async function showSampleData() {
                try {
                    const response = await fetch('/api/demo/sample-data');
                    const data = await response.json();
                    
                    const resultDiv = document.getElementById('result');
                    resultDiv.innerHTML = `
                        <h3>📄 Sample CV Data</h3>
                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px;">
                            <div class="cv-sample">
                                <h4>🌟 Good CV Sample</h4>
                                <pre>${JSON.stringify(data.data.good_cv, null, 2)}</pre>
                            </div>
                            <div class="cv-sample">
                                <h4>⚠️ Poor CV Sample</h4>
                                <pre>${JSON.stringify(data.data.poor_cv, null, 2)}</pre>
                            </div>
                        </div>
                    `;
                    resultDiv.style.display = 'block';
                } catch (error) {
                    alert('Error: ' + error.message);
                }
            }
            
            function displayDemoResults(analysis, type) {
                const resultDiv = document.getElementById('result');
                const data = analysis.data;
                
                resultDiv.innerHTML = `
                    <h3>📊 ${type === 'good' ? 'Good' : 'Poor'} CV Analysis Results</h3>
                    
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0;">
                        <div style="background: ${type === 'good' ? '#e8f5e8' : '#fdf2e8'}; padding: 15px; border-radius: 5px; text-align: center;">
                            <h4>🎯 ATS Score</h4>
                            <div style="font-size: 24px; font-weight: bold; color: ${type === 'good' ? '#27ae60' : '#e67e22'};">${data.ats_analysis.ats_score}/100</div>
                            <div>Grade: ${data.ats_analysis.grade}</div>
                        </div>
                        
                        <div style="background: #e8f4fd; padding: 15px; border-radius: 5px; text-align: center;">
                            <h4>💰 Salary</h4>
                            <div style="font-size: 18px; font-weight: bold; color: #3498db;">${data.salary_prediction.predicted_salary.toLocaleString()} EGP</div>
                            <div style="font-size: 12px; color: #7f8c8d;">Monthly</div>
                        </div>
                        
                        <div style="background: #f0e8ff; padding: 15px; border-radius: 5px; text-align: center;">
                            <h4>🎯 Job Matches</h4>
                            <div style="font-size: 18px; font-weight: bold; color: #9b59b6;">${data.job_matches.length}</div>
                            <div style="font-size: 12px; color: #7f8c8d;">Suitable roles</div>
                        </div>
                    </div>
                    
                    ${data.job_matches.length > 0 ? `
                    <div style="margin: 20px 0;">
                        <h4>🎯 Best Job Matches</h4>
                        <ul>
                            ${data.job_matches.slice(0, 3).map(job => `
                                <li><strong>${job.job_title}</strong> - ${job.match_percentage}% match 
                                (${job.required_skills_match} required skills)</li>
                            `).join('')}
                        </ul>
                    </div>
                    ` : ''}
                    
                    ${data.improvement_suggestions.length > 0 ? `
                    <div style="margin: 20px 0;">
                        <h4>📝 Key Improvement Areas</h4>
                        <ul>
                            ${data.improvement_suggestions.slice(0, 4).map(suggestion => `
                                <li>${suggestion}</li>
                            `).join('')}
                        </ul>
                    </div>
                    ` : '<div style="margin: 20px 0; color: #27ae60;"><strong>✅ No major improvements needed - excellent CV!</strong></div>'}
                `;
                
                resultDiv.style.display = 'block';
                resultDiv.scrollIntoView({ behavior: 'smooth' });
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "2.0.0",
        "environment": "production",
        "models_loaded": True
    }

@app.post("/api/upload-cv")
async def upload_cv(
    file: UploadFile = File(...),
    job_title: str = Form(None),
    experience_level: str = Form("mid"),
    location: str = Form("cairo")
):
    """Upload and process CV file"""
    try:
        # Validate file type
        if file.content_type not in ["application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"]:
            raise HTTPException(status_code=400, detail="Only PDF and DOCX files are supported")
        
        # Read file content
        file_content = await file.read()
        
        # Extract text based on file type
        if file.content_type == "application/pdf":
            extracted_text = extract_text_from_pdf(file_content)
        else:  # DOCX
            extracted_text = extract_text_from_docx(file_content)
        
        if not extracted_text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from the file")
        
        cv_id = f"cv_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return {
            "status": "success",
            "message": "CV uploaded and processed successfully",
            "cv_id": cv_id,
            "extracted_text": extracted_text,
            "file_info": {
                "filename": file.filename,
                "size": len(file_content),
                "type": file.content_type,
                "job_title": job_title,
                "experience_level": experience_level,
                "location": location
            }
        }
        
    except Exception as e:
        logger.error(f"CV upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/api/analyze/comprehensive")
async def comprehensive_analysis(request: CVAnalysisRequest):
    """Comprehensive CV analysis"""
    try:
        # Extract features from CV text
        features = ats_scorer.analyze_cv_text(request.cv_text)
        
        # ATS Analysis
        ats_score = ats_scorer.score_cv(features)
        grade = 'A' if ats_score >= 90 else 'B' if ats_score >= 80 else 'C' if ats_score >= 70 else 'D'
        improvement_suggestions = ats_scorer.get_improvement_suggestions(features)
        
        # Salary Prediction
        salary_prediction = salary_predictor.predict_salary(
            features, 
            request.experience_level, 
            request.location
        )
        
        # Job Matching
        job_matches = job_matcher.match_jobs(features)
        
        cv_id = f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return {
            "status": "success",
            "data": {
                "cv_id": cv_id,
                "timestamp": datetime.now().isoformat(),
                "ats_analysis": {
                    "ats_score": ats_score,
                    "grade": grade,
                    "features_detected": features,
                    "improvement_suggestions": improvement_suggestions
                },
                "salary_prediction": salary_prediction,
                "job_matches": job_matches,
                "improvement_suggestions": improvement_suggestions,
                "overall_score": ats_score,
                "grade": grade
            }
        }
        
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/api/demo/sample-data")
async def get_sample_data():
    """Get sample CV data for testing"""
    return {
        "status": "success",
        "data": {
            "good_cv": {
                "cv_id": "good_cv_001",
                "has_contact_info": 1,
                "has_experience": 1,
                "has_education": 1,
                "has_skills": 1,
                "years_experience": 4,
                "skills": ["Python", "JavaScript", "React", "Node.js", "SQL", "Docker", "AWS"],
                "location": "cairo"
            },
            "poor_cv": {
                "cv_id": "poor_cv_001", 
                "has_contact_info": 0,
                "has_experience": 1,
                "has_education": 0,
                "has_skills": 0,
                "years_experience": 1,
                "skills": ["HTML"],
                "location": "alexandria"
            }
        }
    }

@app.get("/api/stats")
async def get_stats():
    """Get system statistics"""
    return {
        "status": "success",
        "data": {
            "total_data_files": 53,
            "data_categories": 6,
            "models_available": 6,
            "api_version": "2.0.0",
            "environment": "production",
            "features": [
                "CV Upload (PDF/DOCX)",
                "ATS Scoring",
                "Salary Prediction",
                "Job Matching",
                "Improvement Suggestions",
                "Professional Web Interface"
            ]
        }
    }

# Run server function
def run_professional_server(host: str = "0.0.0.0", port: int = 8001):
    """Run the professional FastAPI server"""
    print("🚀 Starting Resume Booster Professional Web App...")
    print(f"📡 Main App: http://{host}:{port}")
    print(f"📚 API Docs: http://{host}:{port}/api/docs")
    print(f"📄 Upload Page: http://{host}:{port}/upload")
    print(f"🧪 Demo Page: http://{host}:{port}/demo")
    print("=" * 60)
    
    uvicorn.run(app, host=host, port=port, log_level="info")

if __name__ == "__main__":
    run_professional_server()
