"""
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
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Resume Booster V2.0 - Egyptian Developer Platform</title>
        <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                color: #333;
            }
            
            .container {
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
            }
            
            .hero {
                text-align: center;
                color: white;
                padding: 60px 0;
            }
            
            .hero h1 {
                font-size: 3.5em;
                margin-bottom: 20px;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            }
            
            .hero p {
                font-size: 1.3em;
                margin-bottom: 30px;
                opacity: 0.9;
            }
            
            .features-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 30px;
                margin: 50px 0;
            }
            
            .feature-card {
                background: white;
                border-radius: 15px;
                padding: 30px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.1);
                transition: transform 0.3s ease, box-shadow 0.3s ease;
            }
            
            .feature-card:hover {
                transform: translateY(-10px);
                box-shadow: 0 20px 40px rgba(0,0,0,0.15);
            }
            
            .feature-icon {
                font-size: 3em;
                margin-bottom: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }
            
            .feature-card h3 {
                font-size: 1.5em;
                margin-bottom: 15px;
                color: #2c3e50;
            }
            
            .feature-card p {
                color: #666;
                line-height: 1.6;
            }
            
            .cta-section {
                text-align: center;
                margin: 60px 0;
            }
            
            .btn {
                display: inline-block;
                padding: 15px 30px;
                margin: 10px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                text-decoration: none;
                border-radius: 50px;
                font-weight: bold;
                transition: transform 0.3s ease;
                box-shadow: 0 5px 15px rgba(0,0,0,0.2);
            }
            
            .btn:hover {
                transform: translateY(-3px);
                box-shadow: 0 8px 25px rgba(0,0,0,0.3);
            }
            
            .stats {
                background: rgba(255,255,255,0.1);
                border-radius: 15px;
                padding: 40px;
                margin: 40px 0;
                backdrop-filter: blur(10px);
                border: 1px solid rgba(255,255,255,0.2);
            }
            
            .stats-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 30px;
            }
            
            .stat-item {
                text-align: center;
                color: white;
            }
            
            .stat-number {
                font-size: 2.5em;
                font-weight: bold;
                margin-bottom: 10px;
            }
            
            .stat-label {
                opacity: 0.9;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="hero">
                <h1><i class="fas fa-rocket"></i> Resume Booster V2.0</h1>
                <p>AI-Powered Career Enhancement Platform for Egyptian Developers</p>
                <p>Enhanced with real Egyptian market intelligence & 100 strategic data files</p>
            </div>
            
            <div class="stats">
                <div class="stats-grid">
                    <div class="stat-item">
                        <div class="stat-number">95%+</div>
                        <div class="stat-label">ATS Scoring Accuracy</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-number">100</div>
                        <div class="stat-label">Strategic Data Files</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-number">85%+</div>
                        <div class="stat-label">Salary Prediction Precision</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-number">V2.0</div>
                        <div class="stat-label">Enhanced Models</div>
                    </div>
                </div>
            </div>
            
            <div class="features-grid">
                <div class="feature-card">
                    <div class="feature-icon"><i class="fas fa-search"></i></div>
                    <h3>ATS Resume Analysis</h3>
                    <p>Advanced parsing with Egyptian market intelligence. Get detailed scoring on contact info, skills relevance, and local market fit with 95%+ accuracy.</p>
                </div>
                
                <div class="feature-card">
                    <div class="feature-icon"><i class="fas fa-money-bill-wave"></i></div>
                    <h3>Salary Prediction</h3>
                    <p>Industry-specific salary predictions for Egyptian market. Includes location multipliers, certification premiums, and experience-based adjustments.</p>
                </div>
                
                <div class="feature-card">
                    <div class="feature-icon"><i class="fas fa-bullseye"></i></div>
                    <h3>Smart Job Matching</h3>
                    <p>AI-powered job recommendations based on skills, experience, and career progression paths specific to Egyptian tech ecosystem.</p>
                </div>
                
                <div class="feature-card">
                    <div class="feature-icon"><i class="fas fa-users"></i></div>
                    <h3>Community Integration</h3>
                    <p>Recognition of Egyptian tech community involvement including GDG Cairo, IBM Developer Egypt, and local tech meetups.</p>
                </div>
                
                <div class="feature-card">
                    <div class="feature-icon"><i class="fas fa-certificate"></i></div>
                    <h3>Certification Scoring</h3>
                    <p>Weighted scoring for certifications with Egyptian market relevance. AWS, Google Cloud, Azure, and local institution recognition.</p>
                </div>
                
                <div class="feature-card">
                    <div class="feature-icon"><i class="fas fa-chart-line"></i></div>
                    <h3>Career Progression</h3>
                    <p>Personalized career advancement recommendations based on real Egyptian market data and industry growth trends.</p>
                </div>
            </div>
            
            <div class="cta-section">
                <a href="/demo" class="btn"><i class="fas fa-play"></i> Try Demo</a>
                <a href="/api/docs" class="btn"><i class="fas fa-book"></i> API Documentation</a>
            </div>
        </div>
    </body>
    </html>
    """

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

@app.get("/demo", response_class=HTMLResponse)
async def demo_page():
    """Interactive demo page for testing all features"""
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Resume Booster Demo - Interactive Testing</title>
        <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
                min-height: 100vh;
                color: #333;
            }
            
            .container {
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
            }
            
            .header {
                text-align: center;
                color: white;
                padding: 40px 0;
            }
            
            .header h1 {
                font-size: 2.5em;
                margin-bottom: 10px;
            }
            
            .header p {
                opacity: 0.9;
                font-size: 1.1em;
            }
            
            .demo-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
                gap: 30px;
                margin: 40px 0;
            }
            
            .demo-card {
                background: white;
                border-radius: 15px;
                padding: 30px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.1);
                transition: transform 0.3s ease;
            }
            
            .demo-card:hover {
                transform: translateY(-5px);
            }
            
            .demo-card h3 {
                color: #2c3e50;
                margin-bottom: 20px;
                font-size: 1.3em;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            
            .form-group {
                margin-bottom: 20px;
            }
            
            .form-group label {
                display: block;
                margin-bottom: 8px;
                font-weight: 600;
                color: #555;
            }
            
            .form-group input, .form-group textarea, .form-group select {
                width: 100%;
                padding: 12px;
                border: 2px solid #e1e5e9;
                border-radius: 8px;
                font-size: 14px;
                transition: border-color 0.3s ease;
            }
            
            .form-group input:focus, .form-group textarea:focus, .form-group select:focus {
                outline: none;
                border-color: #667eea;
            }
            
            .form-group textarea {
                resize: vertical;
                min-height: 120px;
            }
            
            .btn {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                padding: 12px 24px;
                border-radius: 8px;
                cursor: pointer;
                font-weight: 600;
                transition: transform 0.2s ease;
                width: 100%;
                font-size: 16px;
            }
            
            .btn:hover {
                transform: translateY(-2px);
            }
            
            .btn:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }
            
            .result {
                display: none;
                margin-top: 20px;
                padding: 20px;
                background: #f8f9fa;
                border-radius: 8px;
                border-left: 4px solid #667eea;
            }
            
            .result h4 {
                color: #2c3e50;
                margin-bottom: 15px;
            }
            
            .score-circle {
                display: inline-block;
                width: 60px;
                height: 60px;
                border-radius: 50%;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                font-weight: bold;
                font-size: 18px;
                line-height: 60px;
                text-align: center;
                margin-right: 15px;
                vertical-align: middle;
            }
            
            .recommendations {
                background: white;
                padding: 15px;
                border-radius: 8px;
                margin-top: 15px;
            }
            
            .recommendations ul {
                margin-left: 20px;
            }
            
            .recommendations li {
                margin-bottom: 8px;
                color: #666;
            }
            
            .salary-display {
                background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
                color: white;
                padding: 20px;
                border-radius: 8px;
                text-align: center;
                margin: 15px 0;
            }
            
            .salary-display h3 {
                font-size: 2em;
                margin-bottom: 10px;
            }
            
            .job-match {
                background: white;
                border: 1px solid #e1e5e9;
                border-radius: 8px;
                padding: 15px;
                margin: 10px 0;
            }
            
            .job-match h5 {
                color: #2c3e50;
                margin-bottom: 10px;
            }
            
            .match-score {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 4px 12px;
                border-radius: 20px;
                font-size: 12px;
                font-weight: bold;
                float: right;
            }
            
            .loading {
                display: none;
                text-align: center;
                color: #667eea;
                padding: 20px;
            }
            
            .loading i {
                animation: spin 1s linear infinite;
            }
            
            /* File Upload Styles */
            .file-upload-container {
                margin-bottom: 15px;
            }
            
            .file-upload-area {
                border: 2px dashed #667eea;
                border-radius: 8px;
                padding: 30px;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s ease;
                background: #f8f9fa;
            }
            
            .file-upload-area:hover {
                border-color: #764ba2;
                background: #e9ecef;
            }
            
            .file-upload-area i {
                font-size: 2em;
                color: #667eea;
                margin-bottom: 10px;
                display: block;
            }
            
            .file-upload-area p {
                margin: 5px 0;
                color: #666;
            }
            
            .file-info {
                font-size: 12px !important;
                color: #999 !important;
            }
            
            .uploaded-file {
                background: #d4edda;
                border: 1px solid #c3e6cb;
                border-radius: 8px;
                padding: 15px;
                display: flex;
                align-items: center;
                gap: 10px;
                margin-top: 10px;
            }
            
            .uploaded-file i {
                color: #28a745;
                font-size: 1.2em;
            }
            
            .clear-btn {
                background: #dc3545;
                color: white;
                border: none;
                border-radius: 50%;
                width: 25px;
                height: 25px;
                cursor: pointer;
                margin-left: auto;
                font-size: 16px;
                line-height: 1;
            }
            
            .divider {
                text-align: center;
                margin: 20px 0;
                position: relative;
            }
            
            .divider:before {
                content: '';
                position: absolute;
                top: 50%;
                left: 0;
                right: 0;
                height: 1px;
                background: #dee2e6;
            }
            
            .divider span {
                background: white;
                padding: 0 15px;
                color: #666;
                font-weight: 600;
            }
            
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1><i class="fas fa-rocket"></i> Resume Booster Demo</h1>
                <p>Test all Enhanced ML Models V2.0 features with Egyptian market intelligence</p>
            </div>
            
            <div class="demo-grid">
                <!-- Resume Analysis -->
                <div class="demo-card">
                    <h3><i class="fas fa-search"></i> Resume Analysis</h3>
                    
                    <!-- Upload Option -->
                    <div class="form-group">
                        <label for="resumeFile">Upload Resume (PDF/DOCX):</label>
                        <div class="file-upload-container">
                            <input type="file" id="resumeFile" accept=".pdf,.docx,.doc" style="display: none;">
                            <div class="file-upload-area" onclick="document.getElementById('resumeFile').click()">
                                <i class="fas fa-cloud-upload-alt"></i>
                                <p>Click to upload your resume</p>
                                <p class="file-info">PDF or DOCX files only</p>
                            </div>
                            <div class="uploaded-file" id="uploadedFile" style="display: none;">
                                <i class="fas fa-file"></i>
                                <span id="fileName"></span>
                                <button type="button" onclick="clearFile()" class="clear-btn">×</button>
                            </div>
                        </div>
                    </div>
                    
                    <!-- Divider -->
                    <div class="divider">
                        <span>OR</span>
                    </div>
                    
                    <!-- Text Input Option -->
                    <div class="form-group">
                        <label for="resumeText">Paste your resume text:</label>
                        <textarea id="resumeText" placeholder="Copy and paste your resume content here..."></textarea>
                    </div>
                    
                    <button class="btn" onclick="analyzeResume()">
                        <i class="fas fa-search"></i> Analyze Resume
                    </button>
                    <div class="loading" id="resumeLoading">
                        <i class="fas fa-spinner"></i> Analyzing...
                    </div>
                    <div class="result" id="resumeResult"></div>
                </div>
                
                <!-- Salary Prediction -->
                <div class="demo-card">
                    <h3><i class="fas fa-money-bill-wave"></i> Salary Prediction</h3>
                    <div class="form-group">
                        <label for="years">Years of Experience:</label>
                        <input type="number" id="years" min="0" max="20" value="3">
                    </div>
                    <div class="form-group">
                        <label for="skills">Skills (comma-separated):</label>
                        <input type="text" id="skills" placeholder="Python, JavaScript, React, AWS">
                    </div>
                    <div class="form-group">
                        <label for="location">Location:</label>
                        <select id="location">
                            <option value="cairo">Cairo</option>
                            <option value="giza">Giza</option>
                            <option value="alexandria">Alexandria</option>
                            <option value="new_capital">New Administrative Capital</option>
                        </select>
                    </div>
                    <button class="btn" onclick="predictSalary()">
                        <i class="fas fa-calculator"></i> Predict Salary
                    </button>
                    <div class="loading" id="salaryLoading">
                        <i class="fas fa-spinner"></i> Calculating...
                    </div>
                    <div class="result" id="salaryResult"></div>
                </div>
                
                <!-- Job Matching -->
                <div class="demo-card">
                    <h3><i class="fas fa-bullseye"></i> Job Matching</h3>
                    <div class="form-group">
                        <label for="jobYears">Years of Experience:</label>
                        <input type="number" id="jobYears" min="0" max="20" value="2">
                    </div>
                    <div class="form-group">
                        <label for="jobSkills">Technical Skills:</label>
                        <input type="text" id="jobSkills" placeholder="React, Node.js, MongoDB">
                    </div>
                    <div class="form-group">
                        <label for="workArrangement">Work Preference:</label>
                        <select id="workArrangement">
                            <option value="hybrid">Hybrid</option>
                            <option value="remote">Remote</option>
                            <option value="office">Office</option>
                        </select>
                    </div>
                    <button class="btn" onclick="matchJobs()">
                        <i class="fas fa-search"></i> Find Matches
                    </button>
                    <div class="loading" id="jobLoading">
                        <i class="fas fa-spinner"></i> Searching...
                    </div>
                    <div class="result" id="jobResult"></div>
                </div>
            </div>
        </div>
        
        <script>
        // File upload handling
        document.getElementById('resumeFile').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                document.getElementById('fileName').textContent = file.name;
                document.getElementById('uploadedFile').style.display = 'flex';
                document.getElementById('resumeText').value = ''; // Clear text area
            }
        });
        
        function clearFile() {
            document.getElementById('resumeFile').value = '';
            document.getElementById('uploadedFile').style.display = 'none';
        }
        
        async function analyzeResume() {
            const fileInput = document.getElementById('resumeFile');
            const textInput = document.getElementById('resumeText');
            const file = fileInput.files[0];
            const text = textInput.value.trim();
            
            // Check if either file or text is provided
            if (!file && !text) {
                alert('Please either upload a resume file or paste resume text');
                return;
            }
            
            const loading = document.getElementById('resumeLoading');
            const result = document.getElementById('resumeResult');
            const btn = event.target;
            
            loading.style.display = 'block';
            result.style.display = 'none';
            btn.disabled = true;
            
            try {
                let response;
                
                if (file) {
                    // Handle file upload
                    const formData = new FormData();
                    formData.append('file', file);
                    
                    response = await fetch('/api/upload-resume', {
                        method: 'POST',
                        body: formData
                    });
                } else {
                    // Handle text input
                    response = await fetch('/api/analyze-resume', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({text: text, file_type: 'text'})
                    });
                }
                
                const data = await response.json();
                
                if (!response.ok) {
                    throw new Error(data.detail || 'Analysis failed');
                }
                
                loading.style.display = 'none';
                result.style.display = 'block';
                
                const scores = data.data.component_scores || {};
                result.innerHTML = `
                    <h4><i class="fas fa-chart-line"></i> Analysis Results</h4>
                    ${file ? `<p><strong>File:</strong> ${data.filename} (${(data.file_size / 1024).toFixed(1)} KB)</p>` : ''}
                    <div style="margin: 20px 0;">
                        <span class="score-circle">${data.data.overall_score || 0}</span>
                        <strong>Overall ATS Score</strong>
                    </div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin: 20px 0;">
                        <div>Contact Info: <strong>${scores.contact_info || 0}/100</strong></div>
                        <div>Skills Relevance: <strong>${scores.skills_relevance || 0}/100</strong></div>
                        <div>Experience Quality: <strong>${scores.experience_quality || 0}/100</strong></div>
                        <div>Egyptian Market Fit: <strong>${scores.egyptian_market_fit || 0}/100</strong></div>
                    </div>
                    <div class="recommendations">
                        <h5><i class="fas fa-lightbulb"></i> Recommendations:</h5>
                        <ul>
                            ${(data.data.recommendations || []).map(rec => `<li>${rec}</li>`).join('')}
                        </ul>
                    </div>
                `;
            } catch (error) {
                loading.style.display = 'none';
                result.style.display = 'block';
                result.innerHTML = `<div style="color: red;"><i class="fas fa-exclamation-triangle"></i> Error: ${error.message}</div>`;
            } finally {
                btn.disabled = false;
            }
        }
        
        async function predictSalary() {
            const years = parseInt(document.getElementById('years').value);
            const skills = document.getElementById('skills').value.split(',').map(s => s.trim()).filter(s => s);
            const location = document.getElementById('location').value;
            
            const loading = document.getElementById('salaryLoading');
            const result = document.getElementById('salaryResult');
            const btn = event.target;
            
            loading.style.display = 'block';
            result.style.display = 'none';
            btn.disabled = true;
            
            try {
                const response = await fetch('/api/predict-salary', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        years_experience: years,
                        skills: skills,
                        location: location,
                        education: 'bachelor',
                        industry: 'general',
                        certifications: []
                    })
                });
                const data = await response.json();
                
                loading.style.display = 'none';
                result.style.display = 'block';
                
                const salaryData = data.data;
                result.innerHTML = `
                    <h4><i class="fas fa-money-bill-wave"></i> Salary Prediction</h4>
                    <div class="salary-display">
                        <h3>${salaryData.predicted_salary?.toLocaleString() || 'N/A'} ${salaryData.currency || 'EGP'}</h3>
                        <p>Predicted Monthly Salary</p>
                    </div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px;">
                        <div><strong>Range:</strong><br>${salaryData.salary_range?.min?.toLocaleString() || 'N/A'} - ${salaryData.salary_range?.max?.toLocaleString() || 'N/A'} ${salaryData.currency || 'EGP'}</div>
                        <div><strong>Confidence:</strong><br>${((salaryData.confidence_score || 0) * 100).toFixed(1)}%</div>
                    </div>
                `;
            } catch (error) {
                loading.style.display = 'none';
                result.style.display = 'block';
                result.innerHTML = `<div style="color: red;"><i class="fas fa-exclamation-triangle"></i> Error: ${error.message}</div>`;
            } finally {
                btn.disabled = false;
            }
        }
        
        async function matchJobs() {
            const years = parseInt(document.getElementById('jobYears').value);
            const skills = document.getElementById('jobSkills').value.split(',').map(s => s.trim()).filter(s => s);
            const workArrangement = document.getElementById('workArrangement').value;
            
            const loading = document.getElementById('jobLoading');
            const result = document.getElementById('jobResult');
            const btn = event.target;
            
            loading.style.display = 'block';
            result.style.display = 'none';
            btn.disabled = true;
            
            try {
                const response = await fetch('/api/match-jobs', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        years_experience: years,
                        skills: skills,
                        work_arrangement: workArrangement,
                        location_preference: 'cairo'
                    })
                });
                const data = await response.json();
                
                loading.style.display = 'none';
                result.style.display = 'block';
                
                const matches = data.data.job_matches || [];
                result.innerHTML = `
                    <h4><i class="fas fa-bullseye"></i> Job Matches (${matches.length} found)</h4>
                    ${matches.map(match => `
                        <div class="job-match">
                            <span class="match-score">${((match.match_score || 0) * 100).toFixed(0)}% Match</span>
                            <h5>${match.industry || 'Tech Industry'}</h5>
                            <p><strong>Salary:</strong> ${match.salary_range || 'Competitive'}</p>
                            <p><strong>Companies:</strong> ${match.sample_companies?.join(', ') || 'Various companies'}</p>
                            <p><strong>Growth:</strong> ${match.growth_potential || 'Good potential'}</p>
                        </div>
                    `).join('')}
                    ${matches.length === 0 ? '<p style="text-align: center; color: #666;">No matches found. Try different skills or experience level.</p>' : ''}
                `;
            } catch (error) {
                loading.style.display = 'none';
                result.style.display = 'block';
                result.innerHTML = `<div style="color: red;"><i class="fas fa-exclamation-triangle"></i> Error: ${error.message}</div>`;
            } finally {
                btn.disabled = false;
            }
        }
        </script>
    </body>
    </html>
    """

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
        # Validate file type
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
            
        file_extension = file.filename.lower().split('.')[-1]
        if file_extension not in ['pdf', 'docx', 'doc']:
            raise HTTPException(status_code=400, detail="Unsupported file type. Please upload PDF or DOCX files only.")
        
        # Read file content
        content = await file.read()
        
        # Extract text based on file type
        if file_extension == 'pdf':
            text = extract_text_from_pdf(content)
        elif file_extension in ['docx', 'doc']:
            text = extract_text_from_docx(content)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        
        # Validate extracted text
        if not text.strip():
            raise HTTPException(status_code=400, detail="No text could be extracted from the file")
        
        # Analyze the extracted text using enhanced models
        if 'analyze_resume' in model_functions:
            result = model_functions['analyze_resume'](text)
        else:
            # Fallback analysis
            result = {
                "overall_score": 75,
                "component_scores": {
                    "contact_info": 80,
                    "skills_relevance": 70,
                    "experience_quality": 75,
                    "education_background": 80,
                    "egyptian_market_fit": 70
                },
                "recommendations": [
                    "Upload successful - basic analysis completed",
                    "Consider adding more technical skills",
                    "Quantify your achievements with numbers"
                ],
                "model_version": "fallback"
            }
        
        return {
            "success": True,
            "filename": file.filename,
            "file_size": len(content),
            "extracted_text_length": len(text),
            "data": result,
            "timestamp": datetime.now().isoformat()
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/api/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    """Upload and analyze resume file (PDF or DOCX)"""
    try:
        # Read file content
        content = await file.read()
        
        # Extract text based on file type
        if file.filename and file.filename.lower().endswith('.pdf'):
            text = extract_text_from_pdf(content)
        elif file.filename and file.filename.lower().endswith(('.docx', '.doc')):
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
            text += page.extract_text() + "\n"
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
            text += paragraph.text + "\n"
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
