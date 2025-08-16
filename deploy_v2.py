"""
Model Deployment Script for Resume Booster
Updates the web application to use Enhanced ML Models V2.0
"""

import os
import sys
import shutil
from pathlib import Path
import json
from datetime import datetime

def deploy_enhanced_models():
    """Deploy enhanced models V2.0 to web application"""
    
    project_root = Path(__file__).parent
    webapp_backend = project_root / "webapp" / "backend"
    
    print("🚀 Deploying Enhanced ML Models V2.0...")
    
    # Step 1: Backup current API
    backup_api(webapp_backend)
    
    # Step 2: Update API imports and initialization
    update_api_for_v2(webapp_backend)
    
    # Step 3: Create model symlinks or copies
    setup_model_files(project_root)
    
    # Step 4: Update configuration
    update_config(webapp_backend)
    
    print("✅ Enhanced Models V2.0 deployed successfully!")
    print("📝 Web application now uses:")
    print("   - Egyptian market intelligence")
    print("   - Enhanced ATS scoring with community involvement")
    print("   - Improved salary prediction with industry specializations")
    print("   - Advanced job matching with career progression")
    print("   - CI/CD pipeline support for easy updates")

def backup_api(webapp_backend: Path):
    """Backup current API file"""
    api_file = webapp_backend / "professional_api.py"
    if api_file.exists():
        backup_file = webapp_backend / f"professional_api_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.py"
        shutil.copy2(api_file, backup_file)
        print(f"📦 Backed up API to {backup_file.name}")

def update_api_for_v2(webapp_backend: Path):
    """Update API file to properly use V2 models"""
    api_file = webapp_backend / "professional_api.py"
    
    # Create updated API content
    updated_api = '''"""
Professional Resume Booster API V2.0
Enhanced FastAPI backend with Egyptian market intelligence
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

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path for model imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import enhanced models V2
model_functions = {}
try:
    from enhanced_ml_models_v2 import analyze_resume, predict_salary, match_jobs
    model_functions = {
        'analyze_resume': analyze_resume,
        'predict_salary': predict_salary, 
        'match_jobs': match_jobs
    }
    logger.info("✅ Enhanced ML Models V2.0 loaded successfully")
    MODEL_VERSION = "2.0.0"
except ImportError as e:
    logger.error(f"❌ Failed to import enhanced models V2: {e}")
    # Fallback to basic implementation
    MODEL_VERSION = "1.0.0"

# Initialize FastAPI app
app = FastAPI(
    title=f"Resume Booster Professional API V{MODEL_VERSION}",
    description="AI-powered resume analysis platform for Egyptian developers with enhanced market intelligence",
    version=MODEL_VERSION,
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

# Enhanced Pydantic models
class ResumeAnalysisRequest(BaseModel):
    """Request model for resume analysis"""
    text: str = Field(..., description="Resume text content")
    file_type: str = Field(default="text", description="File type (text, pdf, docx)")

class SalaryPredictionRequest(BaseModel):
    """Request model for salary prediction"""
    years_experience: int = Field(..., description="Years of experience")
    skills: List[str] = Field(default=[], description="List of technical skills")
    education: str = Field(default="bachelor", description="Education level")
    location: str = Field(default="cairo", description="Location in Egypt")
    industry: str = Field(default="general", description="Industry specialization")
    certifications: List[str] = Field(default=[], description="Professional certifications")

class JobMatchingRequest(BaseModel):
    """Request model for job matching"""
    years_experience: int = Field(..., description="Years of experience")
    skills: List[str] = Field(default=[], description="List of technical skills")
    preferred_industry: Optional[str] = Field(default=None, description="Preferred industry")
    work_arrangement: str = Field(default="hybrid", description="Preferred work arrangement")
    location_preference: str = Field(default="cairo", description="Location preference")

# API Endpoints

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main application page"""
    try:
        frontend_file = frontend_path / "index.html"
        if frontend_file.exists():
            return frontend_file.read_text(encoding="utf-8")
        else:
            return f"""
            <html>
                <head><title>Resume Booster V{MODEL_VERSION}</title></head>
                <body>
                    <h1>🚀 Resume Booster Professional API V{MODEL_VERSION}</h1>
                    <p>AI-powered resume analysis for Egyptian developers</p>
                    <p><strong>Enhanced Features:</strong></p>
                    <ul>
                        <li>✅ Egyptian market intelligence</li>
                        <li>✅ Community involvement scoring</li>
                        <li>✅ Industry specialization analysis</li>
                        <li>✅ Advanced job matching</li>
                        <li>✅ Real-time salary predictions</li>
                    </ul>
                    <p><a href="/api/docs">📖 API Documentation</a></p>
                    <p><a href="/demo">🎮 Demo Page</a></p>
                </body>
            </html>
            """
    except Exception as e:
        logger.error(f"Error serving root page: {e}")
        return HTMLResponse("<h1>Resume Booster API</h1><p>Error loading frontend</p>")

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "version": MODEL_VERSION,
        "models_loaded": bool(model_functions),
        "timestamp": datetime.now().isoformat(),
        "features": [
            "resume_analysis",
            "salary_prediction", 
            "job_matching",
            "egyptian_market_intelligence"
        ]
    }

@app.post("/api/analyze-resume")
async def analyze_resume_endpoint(request: ResumeAnalysisRequest):
    """Analyze resume and provide ATS score with recommendations"""
    try:
        if 'analyze_resume' in model_functions:
            # Use enhanced models V2
            result = model_functions['analyze_resume'](request.text)
        else:
            # Fallback basic analysis
            result = {
                "overall_score": 75,
                "component_scores": {
                    "contact_info": 85,
                    "skills_relevance": 70,
                    "experience_quality": 75,
                    "education_background": 80,
                    "egyptian_market_fit": 65
                },
                "recommendations": [
                    "Add more technical skills",
                    "Include contact information",
                    "Quantify achievements"
                ],
                "model_version": "fallback"
            }
        
        return {
            "success": True,
            "data": result,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Resume analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/api/predict-salary")
async def predict_salary_endpoint(request: SalaryPredictionRequest):
    """Predict salary based on profile and Egyptian market data"""
    try:
        # Prepare features for model
        features = {
            'years_experience': request.years_experience,
            'programming_languages': request.skills,
            'certifications': request.certifications,
            'high_demand_skills_count': len([s for s in request.skills if s.lower() in ['python', 'javascript', 'react', 'aws']]),
            'industry_experience': [request.industry] if request.industry != 'general' else [],
            'egyptian_company_experience': False,  # Could be enhanced based on profile
            'community_involvement': False,  # Could be enhanced based on profile
            'remote_work_experience': False  # Could be enhanced based on profile
        }
        
        if 'predict_salary' in model_functions:
            # Use enhanced models V2
            result = model_functions['predict_salary'](features, request.location)
        else:
            # Fallback calculation
            base_salary = 10000 + (request.years_experience * 3000)
            if request.education == "master":
                base_salary *= 1.2
            
            result = {
                "predicted_salary": int(base_salary),
                "salary_range": {
                    "min": int(base_salary * 0.8),
                    "max": int(base_salary * 1.3),
                    "median": int(base_salary)
                },
                "currency": "EGP",
                "confidence_score": 0.7,
                "model_version": "fallback"
            }
        
        return {
            "success": True,
            "data": result,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Salary prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/api/match-jobs")
async def match_jobs_endpoint(request: JobMatchingRequest):
    """Match candidate with suitable job opportunities"""
    try:
        # Prepare features for model
        features = {
            'years_experience': request.years_experience,
            'programming_languages': request.skills,
            'technical_skills': request.skills,
            'experience_level': 'junior' if request.years_experience < 2 else 'mid' if request.years_experience < 5 else 'senior',
            'industry_background': [request.preferred_industry] if request.preferred_industry else [],
            'egyptian_market_fit': {
                'local_company_experience': False,
                'community_involvement': False,
                'arabic_support': False,
                'remote_work_ready': request.work_arrangement in ['remote', 'hybrid']
            }
        }
        
        job_preferences = {
            'industry': request.preferred_industry,
            'work_arrangement': request.work_arrangement,
            'location': request.location_preference
        }
        
        if 'match_jobs' in model_functions:
            # Use enhanced models V2
            result = model_functions['match_jobs'](features, job_preferences)
        else:
            # Fallback job matching
            result = {
                "job_matches": [
                    {
                        "industry": "Software Development",
                        "match_score": 0.85,
                        "salary_range": "15,000 - 30,000 EGP",
                        "sample_companies": ["Local tech companies"],
                        "required_skills": request.skills[:3],
                        "growth_potential": "High"
                    }
                ],
                "career_progression": {
                    "next_level": "Senior Developer",
                    "timeline": "2-3 years",
                    "focus_areas": ["Advanced skills", "Leadership"]
                },
                "model_version": "fallback"
            }
        
        return {
            "success": True,
            "data": result,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Job matching error: {e}")
        raise HTTPException(status_code=500, detail=f"Matching failed: {str(e)}")

@app.post("/api/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    """Upload and analyze resume file (PDF or DOCX)"""
    try:
        # Read file content
        content = await file.read()
        
        # Extract text based on file type
        if file.filename.lower().endswith('.pdf'):
            text = extract_text_from_pdf(content)
        elif file.filename.lower().endswith(('.docx', '.doc')):
            text = extract_text_from_docx(content)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Please upload PDF or DOCX.")
        
        # Analyze the extracted text
        if 'analyze_resume' in model_functions:
            result = model_functions['analyze_resume'](text)
        else:
            result = {"overall_score": 70, "model_version": "fallback"}
        
        return {
            "success": True,
            "filename": file.filename,
            "extracted_text": text[:500] + "..." if len(text) > 500 else text,
            "analysis": result,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"File upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.get("/demo", response_class=HTMLResponse)
async def demo_page():
    """Serve demo page for testing the API"""
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Resume Booster V{MODEL_VERSION} - Demo</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            .container {{ max-width: 800px; margin: 0 auto; }}
            .section {{ margin: 30px 0; padding: 20px; border: 1px solid #ddd; border-radius: 8px; }}
            button {{ background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }}
            button:hover {{ background: #0056b3; }}
            textarea {{ width: 100%; height: 200px; padding: 10px; margin: 10px 0; }}
            .result {{ background: #f8f9fa; padding: 15px; margin: 10px 0; border-radius: 4px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🚀 Resume Booster V{MODEL_VERSION} - Demo</h1>
            <p><strong>Enhanced with Egyptian Market Intelligence!</strong></p>
            
            <div class="section">
                <h2>📄 Resume Analysis</h2>
                <textarea id="resumeText" placeholder="Paste your resume text here...">Ahmed Mohamed
Software Engineer
Email: ahmed@email.com
Phone: +20 12 3456 7890
LinkedIn: linkedin.com/in/ahmed

Experience:
Senior Software Engineer at Fawry (2021-Present)
- Developed fintech solutions using Python and React
- Improved payment processing by 30%

Skills: Python, JavaScript, React, AWS, Docker</textarea>
                <button onclick="analyzeResume()">Analyze Resume</button>
                <div id="resumeResult" class="result" style="display:none;"></div>
            </div>
            
            <div class="section">
                <h2>💰 Salary Prediction</h2>
                <p>Years of Experience: <input type="number" id="years" value="5" min="0" max="20"></p>
                <p>Skills: <input type="text" id="skills" value="Python,JavaScript,React,AWS" placeholder="Comma-separated"></p>
                <p>Location: <select id="location">
                    <option value="cairo">Cairo</option>
                    <option value="alexandria">Alexandria</option>
                    <option value="giza">Giza</option>
                </select></p>
                <button onclick="predictSalary()">Predict Salary</button>
                <div id="salaryResult" class="result" style="display:none;"></div>
            </div>
            
            <div class="section">
                <h2>🎯 Job Matching</h2>
                <p>Years of Experience: <input type="number" id="jobYears" value="5" min="0" max="20"></p>
                <p>Skills: <input type="text" id="jobSkills" value="Python,JavaScript,React" placeholder="Comma-separated"></p>
                <p>Work Arrangement: <select id="workArrangement">
                    <option value="hybrid">Hybrid</option>
                    <option value="remote">Remote</option>
                    <option value="office">Office</option>
                </select></p>
                <button onclick="matchJobs()">Find Job Matches</button>
                <div id="jobResult" class="result" style="display:none;"></div>
            </div>
        </div>
        
        <script>
        async function analyzeResume() {{
            const text = document.getElementById('resumeText').value;
            const response = await fetch('/api/analyze-resume', {{
                method: 'POST',
                headers: {{'Content-Type': 'application/json'}},
                body: JSON.stringify({{text: text, file_type: 'text'}})
            }});
            const result = await response.json();
            document.getElementById('resumeResult').style.display = 'block';
            document.getElementById('resumeResult').innerHTML = 
                `<h3>ATS Score: ${{result.data.overall_score}}/100</h3>
                <p><strong>Recommendations:</strong></p>
                <ul>${{result.data.recommendations.map(r => `<li>${{r}}</li>`).join('')}}</ul>
                <p><em>Model Version: ${{result.data.model_version}}</em></p>`;
        }}
        
        async function predictSalary() {{
            const years = parseInt(document.getElementById('years').value);
            const skills = document.getElementById('skills').value.split(',').map(s => s.trim());
            const location = document.getElementById('location').value;
            
            const response = await fetch('/api/predict-salary', {{
                method: 'POST',
                headers: {{'Content-Type': 'application/json'}},
                body: JSON.stringify({{
                    years_experience: years,
                    skills: skills,
                    location: location,
                    education: 'bachelor',
                    industry: 'general',
                    certifications: []
                }})
            }});
            const result = await response.json();
            document.getElementById('salaryResult').style.display = 'block';
            document.getElementById('salaryResult').innerHTML = 
                `<h3>Predicted Salary: ${{result.data.predicted_salary.toLocaleString()}} ${{result.data.currency}}</h3>
                <p>Range: ${{result.data.salary_range.min.toLocaleString()}} - ${{result.data.salary_range.max.toLocaleString()}} ${{result.data.currency}}</p>
                <p>Confidence: ${{(result.data.confidence_score * 100).toFixed(1)}}%</p>`;
        }}
        
        async function matchJobs() {{
            const years = parseInt(document.getElementById('jobYears').value);
            const skills = document.getElementById('jobSkills').value.split(',').map(s => s.trim());
            const workArrangement = document.getElementById('workArrangement').value;
            
            const response = await fetch('/api/match-jobs', {{
                method: 'POST',
                headers: {{'Content-Type': 'application/json'}},
                body: JSON.stringify({{
                    years_experience: years,
                    skills: skills,
                    work_arrangement: workArrangement,
                    location_preference: 'cairo'
                }})
            }});
            const result = await response.json();
            document.getElementById('jobResult').style.display = 'block';
            
            const matches = result.data.job_matches || [];
            document.getElementById('jobResult').innerHTML = 
                `<h3>Job Matches Found: ${{matches.length}}</h3>
                ${{matches.map(match => `
                    <div style="border: 1px solid #ddd; padding: 10px; margin: 10px 0; border-radius: 4px;">
                        <h4>${{match.industry}} (Match: ${{(match.match_score * 100).toFixed(0)}}%)</h4>
                        <p><strong>Salary:</strong> ${{match.salary_range}}</p>
                        <p><strong>Companies:</strong> ${{match.sample_companies?.join(', ')}}</p>
                        <p><strong>Growth Potential:</strong> ${{match.growth_potential}}</p>
                    </div>
                `).join('')}}`;
        }}
        </script>
    </body>
    </html>
    """

# Utility functions
def extract_text_from_pdf(content: bytes) -> str:
    """Extract text from PDF content"""
    try:
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\\n"
        return text.strip()
    except Exception as e:
        logger.error(f"PDF extraction error: {e}")
        raise HTTPException(status_code=400, detail="Failed to extract text from PDF")

def extract_text_from_docx(content: bytes) -> str:
    """Extract text from DOCX content"""
    try:
        doc = docx.Document(io.BytesIO(content))
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\\n"
        return text.strip()
    except Exception as e:
        logger.error(f"DOCX extraction error: {e}")
        raise HTTPException(status_code=400, detail="Failed to extract text from DOCX")

# Run the application
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(
        "professional_api:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        log_level="info"
    )
'''
    
    # Write updated API
    with open(api_file, 'w', encoding='utf-8') as f:
        f.write(updated_api)
    
    print(f"📝 Updated {api_file.name} for Enhanced Models V2.0")

def setup_model_files(project_root: Path):
    """Setup model files for the web application"""
    # Ensure models directory exists
    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    
    # Copy enhanced models V2 to models directory
    enhanced_models_v2 = project_root / "enhanced_ml_models_v2.py"
    if enhanced_models_v2.exists():
        target = models_dir / "enhanced_ml_models_v2.py"
        shutil.copy2(enhanced_models_v2, target)
        print(f"📦 Copied enhanced models V2 to {target}")

def update_config(webapp_backend: Path):
    """Update configuration for V2 deployment"""
    config = {
        "model_version": "2.0.0",
        "deployment_date": datetime.now().isoformat(),
        "features": [
            "egyptian_market_intelligence",
            "enhanced_ats_scoring",
            "industry_specialization_analysis", 
            "community_involvement_scoring",
            "advanced_job_matching",
            "ci_cd_pipeline_support"
        ],
        "data_sources": [
            "egyptian_tech_communities_meetups_2025",
            "egyptian_tech_certification_training_standards_2025",
            "egyptian_remote_work_freelance_patterns_2025",
            "egyptian_tech_specializations_emerging_trends_2025"
        ]
    }
    
    config_file = webapp_backend / "deployment_config.json"
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"⚙️ Updated configuration in {config_file.name}")

def main():
    """Main deployment function"""
    try:
        deploy_enhanced_models()
        
        print("\n🎉 Deployment Complete!")
        print("\n📋 Next Steps:")
        print("1. Run the ML pipeline to train models:")
        print("   python ml_pipeline.py run")
        print("\n2. Start the web application:")
        print("   python webapp/backend/professional_api.py")
        print("\n3. Test the enhanced features:")
        print("   http://localhost:8000/demo")
        print("\n4. Check API documentation:")
        print("   http://localhost:8000/api/docs")
        
    except Exception as e:
        print(f"❌ Deployment failed: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
