"""
Enhanced ML Models for Resume Booster - V2.0
Incorporating strategic Egyptian market data for improved accuracy
With CI/CD pipeline support for easy model updates
"""

import re
import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import logging
import os
import pickle
from dataclasses import dataclass

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ModelConfig:
    """Configuration class for model parameters"""
    version: str = "2.0.0"
    last_updated: str = ""
    data_sources: Optional[List[str]] = None
    egyptian_market_weights: Optional[Dict[str, float]] = None
    
    def __post_init__(self):
        if self.data_sources is None:
            self.data_sources = []
        if self.egyptian_market_weights is None:
            self.egyptian_market_weights = {}

class DataLoader:
    """Load and process strategic Egyptian market data"""
    
    def __init__(self, data_path: str = "data/company_intelligence"):
        self.data_path = Path(data_path)
        self.market_data = {}
        self.load_strategic_data()
    
    def load_strategic_data(self):
        """Load all strategic data files"""
        try:
            # Load community data
            community_file = self.data_path / "egyptian_tech_communities_meetups_2025.json"
            if community_file.exists():
                with open(community_file, 'r', encoding='utf-8') as f:
                    self.market_data['communities'] = json.load(f)
            
            # Load certification data
            cert_file = self.data_path / "egyptian_tech_certification_training_standards_2025.json"
            if cert_file.exists():
                with open(cert_file, 'r', encoding='utf-8') as f:
                    self.market_data['certifications'] = json.load(f)
            
            # Load remote work data
            remote_file = self.data_path / "egyptian_remote_work_freelance_patterns_2025.json"
            if remote_file.exists():
                with open(remote_file, 'r', encoding='utf-8') as f:
                    self.market_data['remote_work'] = json.load(f)
            
            # Load specializations data
            spec_file = self.data_path / "egyptian_tech_specializations_emerging_trends_2025.json"
            if spec_file.exists():
                with open(spec_file, 'r', encoding='utf-8') as f:
                    self.market_data['specializations'] = json.load(f)
            
            logger.info(f"Loaded {len(self.market_data)} strategic data sources")
            
        except Exception as e:
            logger.error(f"Error loading strategic data: {e}")
            self.market_data = {}

class EnhancedATSScorerV2:
    """Enhanced ATS Scorer V2.0 with Egyptian market intelligence"""
    
    def __init__(self, data_loader: Optional[DataLoader] = None):
        self.data_loader = data_loader or DataLoader()
        self.config = ModelConfig(
            version="2.0.0",
            last_updated=datetime.now().isoformat(),
            data_sources=list(self.data_loader.market_data.keys())
        )
        
        # Load Egyptian market-specific weights
        self._load_market_weights()
        
        # Enhanced keyword dictionaries with Egyptian market focus
        self.weighted_keywords = {
            'contact': {
                'high': ['email', 'phone', 'mobile', 'linkedin', 'github', 'whatsapp'],
                'medium': ['contact', 'reach', 'address', 'telegram'],
                'egyptian_patterns': [
                    r'\+20[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}',  # Egyptian phone +20
                    r'01[0-9][-.\s]?\d{3}[-.\s]?\d{4}',  # Egyptian mobile
                    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|eg|org|net)\b',  # Email with .eg
                ]
            },
            'skills': {
                'high_demand_egyptian': self._get_high_demand_skills(),
                'emerging_tech': self._get_emerging_tech_skills(),
                'certification_keywords': self._get_certification_keywords(),
                'community_keywords': self._get_community_keywords()
            },
            'experience': {
                'egyptian_companies': self._get_egyptian_companies(),
                'industry_keywords': self._get_industry_keywords(),
                'remote_work_indicators': self._get_remote_work_keywords()
            }
        }
    
    def _load_market_weights(self):
        """Load Egyptian market-specific scoring weights"""
        weights = {
            'certification_tier_1': 25.0,  # AWS, Google Cloud, Azure
            'certification_tier_2': 15.0,  # Kubernetes, CCNA, Salesforce
            'certification_tier_3': 8.0,   # MongoDB, CompTIA, Google Analytics
            'top_egyptian_university': 20.0,  # Cairo, AUC, GUC
            'iti_graduate': 18.0,
            'community_involvement': 12.0,
            'remote_work_experience': 10.0,
            'fintech_experience': 15.0,
            'ai_ml_skills': 20.0,
            'arabic_support': 8.0
        }
        self.config.egyptian_market_weights = weights
    
    def _get_high_demand_skills(self) -> List[str]:
        """Get high-demand skills from market data"""
        if 'specializations' not in self.data_loader.market_data:
            return ['javascript', 'python', 'react', 'node.js', 'aws', 'docker']
        
        skills = []
        spec_data = self.data_loader.market_data['specializations']
        
        for industry in spec_data.get('industry_specializations', {}).values():
            for lang in industry.get('skill_demands', {}).get('programming_languages', []):
                skills.append(lang.lower())
            for framework in industry.get('skill_demands', {}).get('frameworks', []):
                skills.append(framework.lower())
        
        return list(set(skills))
    
    def _get_emerging_tech_skills(self) -> List[str]:
        """Get emerging technology skills from market data"""
        if 'specializations' not in self.data_loader.market_data:
            return ['ai', 'machine learning', 'blockchain', 'iot', 'devops']
        
        emerging_skills = []
        trends = self.data_loader.market_data['specializations'].get('emerging_technology_trends', {})
        
        for trend in trends.values():
            for skill_level in trend.get('skill_requirements', {}).values():
                if isinstance(skill_level, list):
                    emerging_skills.extend([s.lower() for s in skill_level])
        
        return list(set(emerging_skills))
    
    def _get_certification_keywords(self) -> List[str]:
        """Get certification keywords from market data"""
        if 'certifications' not in self.data_loader.market_data:
            return ['aws', 'azure', 'google cloud', 'oracle', 'cisco']
        
        cert_keywords = []
        cert_data = self.data_loader.market_data['certifications']
        
        for tier in cert_data.get('certification_hierarchy', {}).values():
            for cert in tier.get('certifications', []):
                cert_keywords.append(cert.get('name', '').lower())
        
        return cert_keywords
    
    def _get_community_keywords(self) -> List[str]:
        """Get community involvement keywords"""
        if 'communities' not in self.data_loader.market_data:
            return ['gdg cairo', 'tech meetup', 'developer community']
        
        community_keywords = []
        communities = self.data_loader.market_data['communities'].get('active_tech_communities', [])
        
        for community in communities:
            name = community.get('name', '').lower()
            community_keywords.append(name)
            # Add variations
            if 'gdg' in name:
                community_keywords.append('google developer group')
            if 'cairo' in name:
                community_keywords.append('cairo tech community')
        
        return community_keywords
    
    def _get_egyptian_companies(self) -> List[str]:
        """Get Egyptian company keywords"""
        return [
            'fawry', 'mnt-halan', 'paymob', 'valU', 'sympl',  # Fintech
            'jumia', 'amazon egypt', 'noon', 'b.tech',  # E-commerce
            'vezeeta', 'dawaya', 'chefaa', 'yodawy',  # HealthTech
            'nagwa', 'orcas', 'imadrassa',  # EdTech
            'itworx', 'raya', 'valeo egypt', 'ibm egypt', 'microsoft egypt'  # Traditional
        ]
    
    def _get_industry_keywords(self) -> List[str]:
        """Get industry-specific keywords"""
        return [
            'fintech', 'financial technology', 'payment gateway', 'e-commerce',
            'healthcare technology', 'telemedicine', 'edtech', 'education technology',
            'government digital transformation', 'smart cities', 'iot', 'blockchain'
        ]
    
    def _get_remote_work_keywords(self) -> List[str]:
        """Get remote work experience keywords"""
        return [
            'remote work', 'distributed team', 'work from home', 'virtual collaboration',
            'async communication', 'digital nomad', 'freelance', 'upwork', 'freelancer',
            'remote project', 'virtual team', 'online collaboration'
        ]
    
    def score_resume(self, cv_text: str) -> Dict[str, Any]:
        """Enhanced resume scoring with Egyptian market intelligence"""
        
        # Extract enhanced features
        features = self._extract_enhanced_features(cv_text)
        
        # Calculate component scores
        contact_score = self._calculate_contact_score(features)
        skills_score = self._calculate_skills_score(features, cv_text)
        experience_score = self._calculate_experience_score(features, cv_text)
        education_score = self._calculate_education_score(cv_text)
        egyptian_market_score = self._calculate_egyptian_market_score(cv_text)
        
        # Weighted final score with Egyptian market emphasis
        weights = {
            'contact': 0.15,
            'skills': 0.30,
            'experience': 0.25,
            'education': 0.15,
            'egyptian_market': 0.15
        }
        
        final_score = (
            contact_score * weights['contact'] +
            skills_score * weights['skills'] +
            experience_score * weights['experience'] +
            education_score * weights['education'] +
            egyptian_market_score * weights['egyptian_market']
        )
        
        return {
            'overall_score': min(final_score * 100, 100),
            'component_scores': {
                'contact_info': contact_score * 100,
                'skills_relevance': skills_score * 100,
                'experience_quality': experience_score * 100,
                'education_background': education_score * 100,
                'egyptian_market_fit': egyptian_market_score * 100
            },
            'recommendations': self._generate_recommendations(features, cv_text),
            'model_version': self.config.version,
            'last_updated': self.config.last_updated
        }
    
    def _extract_enhanced_features(self, cv_text: str) -> Dict[str, Any]:
        """Extract enhanced features with Egyptian market focus"""
        cv_lower = cv_text.lower()
        
        features = {
            # Contact information
            'has_egyptian_phone': bool(re.search(r'\+20[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}', cv_text)),
            'has_email': bool(re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', cv_text)),
            'has_linkedin': 'linkedin' in cv_lower,
            'has_github': 'github' in cv_lower,
            
            # Skills and technologies
            'programming_languages': self._extract_programming_languages(cv_text),
            'frameworks': self._extract_frameworks(cv_text),
            'certifications': self._extract_certifications(cv_text),
            'high_demand_skills_count': self._count_high_demand_skills(cv_text),
            
            # Experience
            'years_experience': self._extract_years_experience(cv_text),
            'egyptian_company_experience': self._has_egyptian_company_experience(cv_text),
            'remote_work_experience': self._has_remote_work_experience(cv_text),
            'industry_experience': self._extract_industry_experience(cv_text),
            
            # Education and community
            'education_level': self._extract_education_level(cv_text),
            'egyptian_university': self._has_egyptian_university(cv_text),
            'community_involvement': self._has_community_involvement(cv_text),
            
            # Quality metrics
            'word_count': len(cv_text.split()),
            'has_quantified_achievements': self._has_quantified_achievements(cv_text),
            'arabic_support_mentioned': 'arabic' in cv_lower or 'عربي' in cv_text
        }
        
        return features
    
    def _calculate_contact_score(self, features: Dict[str, Any]) -> float:
        """Calculate contact information score"""
        score = 0.0
        
        if features['has_email']:
            score += 0.4
        if features['has_egyptian_phone']:
            score += 0.3  # Bonus for Egyptian phone format
        elif any(phone_pattern in str(features) for phone_pattern in ['phone', 'mobile']):
            score += 0.2
        if features['has_linkedin']:
            score += 0.2
        if features['has_github']:
            score += 0.1
        
        return min(score, 1.0)
    
    def _calculate_skills_score(self, features: Dict[str, Any], cv_text: str) -> float:
        """Calculate skills relevance score with Egyptian market focus"""
        score = 0.0
        
        # Programming languages (weighted by Egyptian market demand)
        lang_weights = {'javascript': 0.25, 'python': 0.20, 'java': 0.15, 'php': 0.10, 'c#': 0.10}
        for lang, weight in lang_weights.items():
            if lang in features['programming_languages']:
                score += weight
        
        # High-demand skills bonus
        score += min(features['high_demand_skills_count'] * 0.05, 0.3)
        
        # Certifications bonus
        cert_score = min(len(features['certifications']) * 0.1, 0.2)
        score += cert_score
        
        # Emerging tech bonus
        emerging_keywords = self.weighted_keywords['skills']['emerging_tech']
        emerging_count = sum(1 for keyword in emerging_keywords if keyword in cv_text.lower())
        score += min(emerging_count * 0.05, 0.15)
        
        return min(score, 1.0)
    
    def _calculate_experience_score(self, features: Dict[str, Any], cv_text: str) -> float:
        """Calculate experience quality score"""
        score = 0.0
        
        # Years of experience
        years = features['years_experience']
        if years >= 5:
            score += 0.4
        elif years >= 2:
            score += 0.3
        elif years >= 1:
            score += 0.2
        else:
            score += 0.1
        
        # Egyptian company experience bonus
        if features['egyptian_company_experience']:
            score += 0.2
        
        # Remote work experience bonus
        if features['remote_work_experience']:
            score += 0.1
        
        # Industry experience bonus
        if features['industry_experience']:
            score += 0.15
        
        # Quantified achievements bonus
        if features['has_quantified_achievements']:
            score += 0.15
        
        return min(score, 1.0)
    
    def _calculate_education_score(self, cv_text: str) -> float:
        """Calculate education background score"""
        score = 0.0
        cv_lower = cv_text.lower()
        
        # University education
        if any(uni in cv_lower for uni in ['cairo university', 'american university', 'german university']):
            score += 0.5  # Top Egyptian universities
        elif any(uni in cv_lower for uni in ['alexandria university', 'ain shams']):
            score += 0.4  # Other top universities
        elif 'university' in cv_lower or 'bachelor' in cv_lower:
            score += 0.3  # General university education
        
        # ITI or specialized training
        if 'iti' in cv_lower or 'information technology institute' in cv_lower:
            score += 0.3
        
        # Bootcamp or modern training
        if any(bootcamp in cv_lower for bootcamp in ['gomycode', 'route academy', 'eraasoft']):
            score += 0.25
        
        # Advanced degrees
        if 'master' in cv_lower or 'phd' in cv_lower:
            score += 0.2
        
        return min(score, 1.0)
    
    def _calculate_egyptian_market_score(self, cv_text: str) -> float:
        """Calculate Egyptian market fit score"""
        score = 0.0
        cv_lower = cv_text.lower()
        
        # Community involvement
        community_keywords = self.weighted_keywords['skills']['community_keywords']
        community_mentions = sum(1 for keyword in community_keywords if keyword in cv_lower)
        score += min(community_mentions * 0.1, 0.3)
        
        # Arabic language support
        if cv_text.count('arabic') > 0 or 'عربي' in cv_text:
            score += 0.2
        
        # Egyptian market industry experience
        fintech_keywords = ['fintech', 'payment', 'banking', 'financial technology']
        if any(keyword in cv_lower for keyword in fintech_keywords):
            score += 0.25
        
        # Local networking and presence
        if any(location in cv_lower for location in ['cairo', 'alexandria', 'giza', 'egypt']):
            score += 0.15
        
        # Government or enterprise experience
        if any(keyword in cv_lower for keyword in ['government', 'enterprise', 'banking']):
            score += 0.1
        
        return min(score, 1.0)
    
    def _generate_recommendations(self, features: Dict[str, Any], cv_text: str) -> List[str]:
        """Generate personalized recommendations for improvement"""
        recommendations = []
        
        if not features['has_egyptian_phone']:
            recommendations.append("Add Egyptian phone number (+20 format) for local market appeal")
        
        if not features['has_github']:
            recommendations.append("Create GitHub profile to showcase coding projects")
        
        if features['high_demand_skills_count'] < 3:
            recommendations.append("Add more high-demand skills like React, Node.js, AWS, or Python")
        
        if not features['certifications']:
            recommendations.append("Consider getting AWS, Google Cloud, or Azure certifications")
        
        if not features['community_involvement']:
            recommendations.append("Join tech communities like GDG Cairo or IBM Developer Egypt")
        
        if not features['has_quantified_achievements']:
            recommendations.append("Add quantified achievements (e.g., 'Improved performance by 30%')")
        
        if not features['arabic_support_mentioned'] and 'arabic' not in cv_text.lower():
            recommendations.append("Mention Arabic language skills for Egyptian market advantage")
        
        return recommendations
    
    # Helper methods for feature extraction
    def _extract_programming_languages(self, cv_text: str) -> List[str]:
        """Extract programming languages mentioned in CV"""
        languages = ['javascript', 'python', 'java', 'php', 'c#', 'c++', 'ruby', 'go', 'rust', 'kotlin', 'swift']
        found_languages = []
        cv_lower = cv_text.lower()
        
        for lang in languages:
            if lang in cv_lower:
                found_languages.append(lang)
        
        return found_languages
    
    def _extract_frameworks(self, cv_text: str) -> List[str]:
        """Extract frameworks mentioned in CV"""
        frameworks = ['react', 'angular', 'vue', 'node.js', 'django', 'flask', 'spring', 'laravel', 'express']
        found_frameworks = []
        cv_lower = cv_text.lower()
        
        for framework in frameworks:
            if framework in cv_lower:
                found_frameworks.append(framework)
        
        return found_frameworks
    
    def _extract_certifications(self, cv_text: str) -> List[str]:
        """Extract certifications mentioned in CV"""
        cert_keywords = self.weighted_keywords['skills']['certification_keywords']
        found_certs = []
        cv_lower = cv_text.lower()
        
        for cert in cert_keywords:
            if cert in cv_lower:
                found_certs.append(cert)
        
        return found_certs
    
    def _count_high_demand_skills(self, cv_text: str) -> int:
        """Count high-demand skills in Egyptian market"""
        high_demand = self.weighted_keywords['skills']['high_demand_egyptian']
        cv_lower = cv_text.lower()
        
        return sum(1 for skill in high_demand if skill in cv_lower)
    
    def _extract_years_experience(self, cv_text: str) -> int:
        """Extract years of experience from CV"""
        patterns = [
            r'(\d+)\+?\s*years?\s*of\s*experience',
            r'experience:\s*(\d+)',
            r'(\d+)\s*years?\s*experience'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, cv_text, re.IGNORECASE)
            if match:
                return int(match.group(1))
        
        # Try to calculate from date ranges
        date_matches = re.findall(r'(\d{4})\s*-\s*(\d{4}|present|current)', cv_text, re.IGNORECASE)
        total_years = 0
        current_year = datetime.now().year
        
        for start, end in date_matches:
            start_year = int(start)
            end_year = current_year if end.lower() in ['present', 'current'] else int(end)
            total_years += max(0, end_year - start_year)
        
        return total_years
    
    def _has_egyptian_company_experience(self, cv_text: str) -> bool:
        """Check if candidate has Egyptian company experience"""
        egyptian_companies = self.weighted_keywords['experience']['egyptian_companies']
        cv_lower = cv_text.lower()
        
        return any(company in cv_lower for company in egyptian_companies)
    
    def _has_remote_work_experience(self, cv_text: str) -> bool:
        """Check if candidate has remote work experience"""
        remote_keywords = self.weighted_keywords['experience']['remote_work_indicators']
        cv_lower = cv_text.lower()
        
        return any(keyword in cv_lower for keyword in remote_keywords)
    
    def _extract_industry_experience(self, cv_text: str) -> List[str]:
        """Extract industry experience"""
        industry_keywords = self.weighted_keywords['experience']['industry_keywords']
        cv_lower = cv_text.lower()
        
        return [keyword for keyword in industry_keywords if keyword in cv_lower]
    
    def _extract_education_level(self, cv_text: str) -> str:
        """Extract education level"""
        cv_lower = cv_text.lower()
        
        if 'phd' in cv_lower or 'doctorate' in cv_lower:
            return 'doctorate'
        elif 'master' in cv_lower:
            return 'masters'
        elif 'bachelor' in cv_lower:
            return 'bachelors'
        elif 'diploma' in cv_lower:
            return 'diploma'
        else:
            return 'other'
    
    def _has_egyptian_university(self, cv_text: str) -> bool:
        """Check if candidate attended Egyptian university"""
        egyptian_unis = [
            'cairo university', 'american university cairo', 'german university cairo',
            'alexandria university', 'ain shams university', 'helwan university',
            'zagazig university', 'mansoura university', 'assiut university'
        ]
        cv_lower = cv_text.lower()
        
        return any(uni in cv_lower for uni in egyptian_unis)
    
    def _has_community_involvement(self, cv_text: str) -> bool:
        """Check if candidate has tech community involvement"""
        community_keywords = self.weighted_keywords['skills']['community_keywords']
        cv_lower = cv_text.lower()
        
        return any(keyword in cv_lower for keyword in community_keywords)
    
    def _has_quantified_achievements(self, cv_text: str) -> bool:
        """Check if CV contains quantified achievements"""
        quantity_patterns = [
            r'\d+%',  # Percentages
            r'\$\d+',  # Dollar amounts
            r'\d+\s*(users|customers|clients)',  # User numbers
            r'(increased|improved|reduced|optimized).*\d+',  # Performance metrics
        ]
        
        return any(re.search(pattern, cv_text, re.IGNORECASE) for pattern in quantity_patterns)

class EnhancedSalaryPredictorV2:
    """Enhanced Salary Predictor V2.0 with Egyptian market data"""
    
    def __init__(self, data_loader: Optional[DataLoader] = None):
        self.data_loader = data_loader or DataLoader()
        self.config = ModelConfig(
            version="2.0.0",
            last_updated=datetime.now().isoformat()
        )
        
        # Load Egyptian salary data
        self._load_salary_data()
    
    def _load_salary_data(self):
        """Load Egyptian market salary data"""
        # Base salary ranges for Egyptian market (in EGP)
        self.base_salaries = {
            'junior': {'min': 6000, 'max': 15000, 'median': 10000},
            'mid': {'min': 12000, 'max': 28000, 'median': 18000},
            'senior': {'min': 22000, 'max': 45000, 'median': 30000},
            'lead': {'min': 35000, 'max': 65000, 'median': 45000}
        }
        
        # Industry multipliers from our strategic data
        self.industry_multipliers = {
            'fintech': 1.25,
            'healthcare_tech': 1.20,
            'ai_ml': 1.40,
            'blockchain': 1.35,
            'government': 0.90,
            'e_commerce': 1.10,
            'edtech': 1.05,
            'enterprise': 1.15
        }
        
        # Location multipliers
        self.location_multipliers = {
            'cairo': 1.0,
            'new_administrative_capital': 1.1,
            'alexandria': 0.85,
            'giza': 0.95,
            'other': 0.80
        }
        
        # Certification premiums
        self.certification_premiums = {
            'aws': 0.25,
            'google_cloud': 0.20,
            'azure': 0.18,
            'oracle': 0.15,
            'kubernetes': 0.12,
            'cisco': 0.10
        }
    
    def predict_salary(self, resume_features: Dict[str, Any], location: str = "cairo") -> Dict[str, Any]:
        """Predict salary based on enhanced features and Egyptian market data"""
        
        # Determine experience level
        years_exp = resume_features.get('years_experience', 0)
        exp_level = self._categorize_experience(years_exp)
        
        # Get base salary
        base_salary = self.base_salaries[exp_level]['median']
        
        # Apply industry multiplier
        industry = self._detect_industry(resume_features)
        industry_multiplier = self.industry_multipliers.get(industry, 1.0)
        
        # Apply location multiplier
        location_multiplier = self.location_multipliers.get(location.lower(), 1.0)
        
        # Apply certification premium
        cert_premium = self._calculate_certification_premium(resume_features)
        
        # Apply skills premium
        skills_premium = self._calculate_skills_premium(resume_features)
        
        # Apply community involvement bonus
        community_bonus = 0.1 if resume_features.get('community_involvement', False) else 0.0
        
        # Apply remote work premium
        remote_premium = 0.05 if resume_features.get('remote_work_experience', False) else 0.0
        
        # Calculate final salary
        total_multiplier = (
            industry_multiplier * 
            location_multiplier * 
            (1 + cert_premium + skills_premium + community_bonus + remote_premium)
        )
        
        predicted_salary = int(base_salary * total_multiplier)
        
        # Calculate range
        salary_range = {
            'min': int(predicted_salary * 0.8),
            'max': int(predicted_salary * 1.3),
            'median': predicted_salary
        }
        
        return {
            'predicted_salary': predicted_salary,
            'salary_range': salary_range,
            'currency': 'EGP',
            'breakdown': {
                'base_salary': base_salary,
                'experience_level': exp_level,
                'industry': industry,
                'location': location,
                'multipliers': {
                    'industry': industry_multiplier,
                    'location': location_multiplier,
                    'certifications': cert_premium,
                    'skills': skills_premium,
                    'community': community_bonus,
                    'remote_work': remote_premium
                }
            },
            'model_version': self.config.version,
            'confidence_score': self._calculate_confidence(resume_features)
        }
    
    def _categorize_experience(self, years: int) -> str:
        """Categorize experience level"""
        if years >= 8:
            return 'lead'
        elif years >= 4:
            return 'senior'
        elif years >= 2:
            return 'mid'
        else:
            return 'junior'
    
    def _detect_industry(self, features: Dict[str, Any]) -> str:
        """Detect industry from resume features"""
        # Check for industry keywords in experience
        industry_exp = features.get('industry_experience', [])
        
        if any('fintech' in exp or 'payment' in exp for exp in industry_exp):
            return 'fintech'
        elif any('health' in exp or 'medical' in exp for exp in industry_exp):
            return 'healthcare_tech'
        elif any('ai' in exp or 'machine learning' in exp for exp in industry_exp):
            return 'ai_ml'
        elif any('blockchain' in exp for exp in industry_exp):
            return 'blockchain'
        elif any('government' in exp for exp in industry_exp):
            return 'government'
        elif any('ecommerce' in exp or 'e-commerce' in exp for exp in industry_exp):
            return 'e_commerce'
        elif any('education' in exp or 'edtech' in exp for exp in industry_exp):
            return 'edtech'
        else:
            return 'enterprise'
    
    def _calculate_certification_premium(self, features: Dict[str, Any]) -> float:
        """Calculate certification premium"""
        certifications = features.get('certifications', [])
        total_premium = 0.0
        
        for cert in certifications:
            cert_lower = cert.lower()
            for cert_key, premium in self.certification_premiums.items():
                if cert_key in cert_lower:
                    total_premium += premium
                    break
        
        return min(total_premium, 0.5)  # Cap at 50% premium
    
    def _calculate_skills_premium(self, features: Dict[str, Any]) -> float:
        """Calculate skills premium"""
        high_demand_count = features.get('high_demand_skills_count', 0)
        
        # Premium for high-demand skills
        skills_premium = min(high_demand_count * 0.05, 0.3)
        
        # Bonus for emerging technologies
        emerging_skills = ['ai', 'machine learning', 'blockchain', 'kubernetes', 'devops']
        programming_langs = features.get('programming_languages', [])
        frameworks = features.get('frameworks', [])
        
        all_skills = programming_langs + frameworks
        emerging_count = sum(1 for skill in all_skills if any(emerging in skill.lower() for emerging in emerging_skills))
        
        skills_premium += min(emerging_count * 0.03, 0.15)
        
        return skills_premium
    
    def _calculate_confidence(self, features: Dict[str, Any]) -> float:
        """Calculate prediction confidence score"""
        confidence = 0.5  # Base confidence
        
        # Increase confidence based on available data
        if features.get('years_experience', 0) > 0:
            confidence += 0.2
        if features.get('programming_languages'):
            confidence += 0.1
        if features.get('certifications'):
            confidence += 0.1
        if features.get('egyptian_company_experience'):
            confidence += 0.1
        
        return min(confidence, 1.0)

class EnhancedJobMatcherV2:
    """Enhanced Job Matcher V2.0 with Egyptian market intelligence"""
    
    def __init__(self, data_loader: Optional[DataLoader] = None):
        self.data_loader = data_loader or DataLoader()
        self.config = ModelConfig(
            version="2.0.0",
            last_updated=datetime.now().isoformat()
        )
    
    def match_jobs(self, resume_features: Dict[str, Any], job_preferences: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Match candidate with suitable job opportunities"""
        
        if job_preferences is None:
            job_preferences = {}
        
        # Get candidate profile
        candidate_profile = self._build_candidate_profile(resume_features)
        
        # Generate job recommendations
        job_matches = self._generate_job_matches(candidate_profile, job_preferences)
        
        # Career progression suggestions
        career_progression = self._suggest_career_progression(candidate_profile)
        
        return {
            'candidate_profile': candidate_profile,
            'job_matches': job_matches,
            'career_progression': career_progression,
            'market_insights': self._get_market_insights(candidate_profile),
            'model_version': self.config.version
        }
    
    def _build_candidate_profile(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Build comprehensive candidate profile"""
        return {
            'experience_level': self._categorize_experience(features.get('years_experience', 0)),
            'technical_skills': features.get('programming_languages', []) + features.get('frameworks', []),
            'certifications': features.get('certifications', []),
            'industry_background': features.get('industry_experience', []),
            'egyptian_market_fit': {
                'local_company_experience': features.get('egyptian_company_experience', False),
                'community_involvement': features.get('community_involvement', False),
                'arabic_support': features.get('arabic_support_mentioned', False),
                'remote_work_ready': features.get('remote_work_experience', False)
            },
            'strengths': self._identify_strengths(features),
            'growth_areas': self._identify_growth_areas(features)
        }
    
    def _generate_job_matches(self, profile: Dict[str, Any], preferences: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate job matches based on profile and preferences"""
        matches = []
        
        # Fintech opportunities
        if self._is_good_fit_for_industry(profile, 'fintech'):
            matches.append({
                'industry': 'Fintech',
                'sample_companies': ['Fawry', 'MNT-Halan', 'Paymob', 'ValU'],
                'match_score': self._calculate_industry_match_score(profile, 'fintech'),
                'required_skills': ['JavaScript', 'Python', 'Payment APIs', 'Security'],
                'salary_range': '15,000 - 45,000 EGP',
                'growth_potential': 'Very High',
                'remote_options': 'Hybrid/Remote available'
            })
        
        # E-commerce opportunities
        if self._is_good_fit_for_industry(profile, 'ecommerce'):
            matches.append({
                'industry': 'E-commerce',
                'sample_companies': ['Jumia Egypt', 'Amazon Egypt', 'Noon', 'B.TECH'],
                'match_score': self._calculate_industry_match_score(profile, 'ecommerce'),
                'required_skills': ['PHP', 'JavaScript', 'Laravel', 'MySQL'],
                'salary_range': '12,000 - 35,000 EGP',
                'growth_potential': 'High',
                'remote_options': 'Mostly hybrid'
            })
        
        # AI/ML opportunities
        if self._is_good_fit_for_industry(profile, 'ai_ml'):
            matches.append({
                'industry': 'AI/Machine Learning',
                'sample_companies': ['IBM Egypt', 'Microsoft Egypt', 'AI Startups'],
                'match_score': self._calculate_industry_match_score(profile, 'ai_ml'),
                'required_skills': ['Python', 'TensorFlow', 'Data Science', 'APIs'],
                'salary_range': '20,000 - 60,000 EGP',
                'growth_potential': 'Extremely High',
                'remote_options': 'Fully remote available'
            })
        
        # Enterprise/Government opportunities
        if self._is_good_fit_for_industry(profile, 'enterprise'):
            matches.append({
                'industry': 'Enterprise/Government',
                'sample_companies': ['ITWORX', 'Raya Integration', 'Government Projects'],
                'match_score': self._calculate_industry_match_score(profile, 'enterprise'),
                'required_skills': ['Java', '.NET', 'Oracle', 'Enterprise Architecture'],
                'salary_range': '12,000 - 35,000 EGP',
                'growth_potential': 'Stable',
                'remote_options': 'Limited remote'
            })
        
        # Sort by match score
        matches.sort(key=lambda x: x['match_score'], reverse=True)
        
        return matches[:5]  # Return top 5 matches
    
    def _is_good_fit_for_industry(self, profile: Dict[str, Any], industry: str) -> bool:
        """Check if candidate is a good fit for specific industry"""
        skills = [skill.lower() for skill in profile['technical_skills']]
        industry_bg = [bg.lower() for bg in profile['industry_background']]
        
        industry_requirements = {
            'fintech': ['javascript', 'python', 'java', 'payment', 'security'],
            'ecommerce': ['php', 'javascript', 'laravel', 'magento', 'mysql'],
            'ai_ml': ['python', 'tensorflow', 'machine learning', 'data science'],
            'enterprise': ['java', '.net', 'oracle', 'enterprise', 'architecture']
        }
        
        required_skills = industry_requirements.get(industry, [])
        skill_match = sum(1 for req in required_skills if any(req in skill for skill in skills))
        
        # Industry experience bonus
        industry_exp_bonus = 1 if any(industry in bg for bg in industry_bg) else 0
        
        return skill_match >= 2 or industry_exp_bonus > 0
    
    def _calculate_industry_match_score(self, profile: Dict[str, Any], industry: str) -> float:
        """Calculate match score for specific industry"""
        score = 0.0
        
        # Technical skills match
        skills = [skill.lower() for skill in profile['technical_skills']]
        industry_requirements = {
            'fintech': ['javascript', 'python', 'java', 'react', 'node.js'],
            'ecommerce': ['php', 'javascript', 'laravel', 'mysql', 'vue.js'],
            'ai_ml': ['python', 'tensorflow', 'pytorch', 'scikit-learn'],
            'enterprise': ['java', '.net', 'oracle', 'spring', 'sql server']
        }
        
        required_skills = industry_requirements.get(industry, [])
        skill_matches = sum(1 for req in required_skills if any(req in skill for skill in skills))
        score += min(skill_matches / len(required_skills), 1.0) * 0.4
        
        # Experience level fit
        exp_level = profile['experience_level']
        if exp_level in ['mid', 'senior']:
            score += 0.3
        elif exp_level == 'junior':
            score += 0.2
        else:
            score += 0.4
        
        # Egyptian market fit
        market_fit = profile['egyptian_market_fit']
        if market_fit['local_company_experience']:
            score += 0.1
        if market_fit['community_involvement']:
            score += 0.1
        if market_fit['arabic_support']:
            score += 0.05
        if market_fit['remote_work_ready']:
            score += 0.05
        
        return min(score, 1.0)
    
    def _suggest_career_progression(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        """Suggest career progression paths"""
        current_level = profile['experience_level']
        
        progression_paths = {
            'junior': {
                'next_level': 'Mid-Level Developer',
                'timeline': '2-3 years',
                'focus_areas': ['Deepen technical skills', 'Learn frameworks', 'Build portfolio'],
                'recommended_certifications': ['AWS Cloud Practitioner', 'MongoDB Developer'],
                'skill_gaps': self._identify_junior_skill_gaps(profile)
            },
            'mid': {
                'next_level': 'Senior Developer / Tech Lead',
                'timeline': '2-4 years',
                'focus_areas': ['System design', 'Mentoring', 'Architecture decisions'],
                'recommended_certifications': ['AWS Solutions Architect', 'Azure Developer'],
                'skill_gaps': self._identify_mid_skill_gaps(profile)
            },
            'senior': {
                'next_level': 'Engineering Manager / Principal Engineer',
                'timeline': '3-5 years',
                'focus_areas': ['Team leadership', 'Strategic planning', 'Cross-functional collaboration'],
                'recommended_certifications': ['PMP', 'AWS Professional', 'Leadership training'],
                'skill_gaps': self._identify_senior_skill_gaps(profile)
            },
            'lead': {
                'next_level': 'Director of Engineering / CTO',
                'timeline': '4-6 years',
                'focus_areas': ['Business strategy', 'Organizational leadership', 'Technology vision'],
                'recommended_certifications': ['Executive MBA', 'Advanced leadership programs'],
                'skill_gaps': self._identify_lead_skill_gaps(profile)
            }
        }
        
        return progression_paths.get(current_level, progression_paths['junior'])
    
    def _get_market_insights(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        """Get Egyptian market insights for the candidate"""
        return {
            'market_demand': self._assess_market_demand(profile),
            'salary_trends': self._get_salary_trends(profile),
            'skill_recommendations': self._get_skill_recommendations(profile),
            'networking_opportunities': self._get_networking_opportunities(profile)
        }
    
    def _categorize_experience(self, years: int) -> str:
        """Categorize experience level"""
        if years >= 8:
            return 'lead'
        elif years >= 4:
            return 'senior'
        elif years >= 2:
            return 'mid'
        else:
            return 'junior'
    
    def _identify_strengths(self, features: Dict[str, Any]) -> List[str]:
        """Identify candidate strengths"""
        strengths = []
        
        if features.get('certifications'):
            strengths.append('Industry certifications')
        
        if features.get('years_experience', 0) >= 5:
            strengths.append('Extensive experience')
        
        if features.get('community_involvement'):
            strengths.append('Community engagement')
        
        if features.get('remote_work_experience'):
            strengths.append('Remote work capability')
        
        if features.get('egyptian_company_experience'):
            strengths.append('Local market knowledge')
        
        if len(features.get('programming_languages', [])) >= 3:
            strengths.append('Diverse technical skills')
        
        return strengths
    
    def _identify_growth_areas(self, features: Dict[str, Any]) -> List[str]:
        """Identify areas for growth"""
        growth_areas = []
        
        if not features.get('certifications'):
            growth_areas.append('Professional certifications')
        
        if not features.get('community_involvement'):
            growth_areas.append('Tech community participation')
        
        if not features.get('has_quantified_achievements'):
            growth_areas.append('Quantified impact measurement')
        
        if len(features.get('programming_languages', [])) < 2:
            growth_areas.append('Technical skill diversification')
        
        return growth_areas
    
    def _identify_junior_skill_gaps(self, profile: Dict[str, Any]) -> List[str]:
        """Identify skill gaps for junior developers"""
        gaps = []
        skills = [s.lower() for s in profile['technical_skills']]
        
        if 'javascript' not in skills:
            gaps.append('JavaScript fundamentals')
        if not any('react' in s or 'angular' in s or 'vue' in s for s in skills):
            gaps.append('Modern frontend framework')
        if not any('node' in s or 'express' in s for s in skills):
            gaps.append('Backend development')
        if not profile['egyptian_market_fit']['community_involvement']:
            gaps.append('Tech community engagement')
        
        return gaps
    
    def _identify_mid_skill_gaps(self, profile: Dict[str, Any]) -> List[str]:
        """Identify skill gaps for mid-level developers"""
        gaps = []
        
        if not profile['certifications']:
            gaps.append('Cloud certifications (AWS/Azure)')
        
        profile_str = str(profile).lower()
        if 'docker' not in profile_str and 'kubernetes' not in profile_str:
            gaps.append('Containerization and orchestration')
        
        if not profile['egyptian_market_fit']['remote_work_ready']:
            gaps.append('Remote work and collaboration skills')
        
        return gaps
    
    def _identify_senior_skill_gaps(self, profile: Dict[str, Any]) -> List[str]:
        """Identify skill gaps for senior developers"""
        gaps = []
        
        profile_str = str(profile).lower()
        if 'architect' not in profile_str and 'design' not in profile_str:
            gaps.append('System architecture and design')
        
        if not profile['egyptian_market_fit']['community_involvement']:
            gaps.append('Thought leadership and mentoring')
        
        return gaps
    
    def _identify_lead_skill_gaps(self, profile: Dict[str, Any]) -> List[str]:
        """Identify skill gaps for tech leads"""
        gaps = []
        
        gaps.append('Strategic business alignment')
        gaps.append('Cross-functional team leadership')
        gaps.append('Technology roadmap planning')
        
        return gaps
    
    def _assess_market_demand(self, profile: Dict[str, Any]) -> str:
        """Assess market demand for candidate profile"""
        skills = profile['technical_skills']
        high_demand_skills = ['javascript', 'python', 'react', 'aws', 'docker']
        
        demand_score = sum(1 for skill in skills if any(hds in skill.lower() for hds in high_demand_skills))
        
        if demand_score >= 3:
            return 'Very High'
        elif demand_score >= 2:
            return 'High'
        elif demand_score >= 1:
            return 'Medium'
        else:
            return 'Developing'
    
    def _get_salary_trends(self, profile: Dict[str, Any]) -> Dict[str, str]:
        """Get salary trends for candidate profile"""
        return {
            'current_market': 'Growing steadily in Egyptian tech sector',
            'next_12_months': 'Expected 15-20% increase for skilled developers',
            'growth_drivers': 'Digital transformation and fintech expansion'
        }
    
    def _get_skill_recommendations(self, profile: Dict[str, Any]) -> List[str]:
        """Get personalized skill recommendations"""
        recommendations = []
        skills = [s.lower() for s in profile['technical_skills']]
        
        if 'python' not in skills:
            recommendations.append('Python - High demand in AI/ML and fintech')
        if 'aws' not in ' '.join(skills):
            recommendations.append('AWS Cloud - Essential for modern development')
        if 'docker' not in ' '.join(skills):
            recommendations.append('Docker - Critical for DevOps and deployment')
        
        return recommendations
    
    def _get_networking_opportunities(self, profile: Dict[str, Any]) -> List[str]:
        """Get networking opportunities"""
        return [
            'GDG Cairo - Google Developer Group meetups',
            'Cairo Code & Coffee - Software development discussions',
            'IBM Developer Egypt - Enterprise technology events',
            'Egyptian tech startups networking events',
            'LinkedIn Egyptian developers community'
        ]

# Model versioning and CI/CD support
class ModelManager:
    """Manage model versions and updates"""
    
    def __init__(self, models_directory: str = "models"):
        self.models_directory = Path(models_directory)
        self.models_directory.mkdir(exist_ok=True)
        
        # Initialize models
        self.data_loader = DataLoader()
        self.ats_scorer = EnhancedATSScorerV2(self.data_loader)
        self.salary_predictor = EnhancedSalaryPredictorV2(self.data_loader)
        self.job_matcher = EnhancedJobMatcherV2(self.data_loader)
    
    def save_models(self) -> str:
        """Save current model state for CI/CD"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_dir = self.models_directory / f"v2.0.0_{timestamp}"
        version_dir.mkdir(exist_ok=True)
        
        # Save models
        with open(version_dir / "ats_scorer.pkl", 'wb') as f:
            pickle.dump(self.ats_scorer, f)
        
        with open(version_dir / "salary_predictor.pkl", 'wb') as f:
            pickle.dump(self.salary_predictor, f)
        
        with open(version_dir / "job_matcher.pkl", 'wb') as f:
            pickle.dump(self.job_matcher, f)
        
        # Save configuration
        config = {
            'version': '2.0.0',
            'timestamp': timestamp,
            'data_sources': list(self.data_loader.market_data.keys()),
            'model_configs': {
                'ats_scorer': self.ats_scorer.config.__dict__,
                'salary_predictor': self.salary_predictor.config.__dict__,
                'job_matcher': self.job_matcher.config.__dict__
            }
        }
        
        with open(version_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Models saved to {version_dir}")
        return str(version_dir)
    
    def load_models(self, version_path: str):
        """Load models from specific version"""
        version_dir = Path(version_path)
        
        try:
            with open(version_dir / "ats_scorer.pkl", 'rb') as f:
                self.ats_scorer = pickle.load(f)
            
            with open(version_dir / "salary_predictor.pkl", 'rb') as f:
                self.salary_predictor = pickle.load(f)
            
            with open(version_dir / "job_matcher.pkl", 'rb') as f:
                self.job_matcher = pickle.load(f)
            
            logger.info(f"Models loaded from {version_dir}")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
    
    def get_latest_version(self) -> Optional[str]:
        """Get latest model version"""
        if not self.models_directory.exists():
            return None
        
        versions = [d for d in self.models_directory.iterdir() if d.is_dir()]
        if not versions:
            return None
        
        # Sort by creation time
        latest = max(versions, key=lambda d: d.stat().st_mtime)
        return str(latest)
    
    def update_data_and_retrain(self):
        """Update data and retrain models (for CI/CD pipeline)"""
        # Reload strategic data
        self.data_loader = DataLoader()
        
        # Reinitialize models with new data
        self.ats_scorer = EnhancedATSScorerV2(self.data_loader)
        self.salary_predictor = EnhancedSalaryPredictorV2(self.data_loader)
        self.job_matcher = EnhancedJobMatcherV2(self.data_loader)
        
        # Save updated models
        return self.save_models()

# API interface for web application
def get_model_manager() -> ModelManager:
    """Get initialized model manager for web app"""
    manager = ModelManager()
    
    # Try to load latest version, otherwise use current
    latest = manager.get_latest_version()
    if latest:
        try:
            manager.load_models(latest)
        except Exception as e:
            logger.warning(f"Could not load latest models, using current: {e}")
    
    return manager

# Main API functions for web app integration
def analyze_resume(cv_text: str) -> Dict[str, Any]:
    """Main API function for resume analysis"""
    manager = get_model_manager()
    return manager.ats_scorer.score_resume(cv_text)

def predict_salary(resume_features: Dict[str, Any], location: str = "cairo") -> Dict[str, Any]:
    """Main API function for salary prediction"""
    manager = get_model_manager()
    return manager.salary_predictor.predict_salary(resume_features, location)

def match_jobs(resume_features: Dict[str, Any], job_preferences: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Main API function for job matching"""
    manager = get_model_manager()
    return manager.job_matcher.match_jobs(resume_features, job_preferences)

if __name__ == "__main__":
    # Example usage and testing
    sample_cv = """
    John Doe
    Software Engineer
    Email: john.doe@email.com
    Phone: +20 10 1234 5678
    LinkedIn: linkedin.com/in/johndoe
    GitHub: github.com/johndoe
    
    Experience:
    Senior Software Engineer at Fawry (2022-Present)
    - Developed payment gateway integrations using Python and Django
    - Improved system performance by 40%
    - Led team of 4 developers
    
    Mid-Level Developer at ITWORX (2020-2022)
    - Built e-commerce platforms using JavaScript, React, and Node.js
    - Worked with AWS services and Docker containers
    
    Education:
    Bachelor of Computer Science - Cairo University (2016-2020)
    
    Skills:
    Python, JavaScript, React, Node.js, Django, AWS, Docker, MySQL, PostgreSQL
    
    Certifications:
    AWS Certified Solutions Architect Associate
    
    Community:
    Active member of GDG Cairo
    Speaker at Cairo Code & Coffee meetups
    
    Languages:
    Arabic (Native), English (Fluent)
    """
    
    # Test the enhanced models
    print("Testing Enhanced Models V2.0...")
    
    # Test ATS Scorer
    ats_result = analyze_resume(sample_cv)
    print(f"ATS Score: {ats_result['overall_score']:.1f}")
    print(f"Model Version: {ats_result['model_version']}")
    
    # Test Salary Predictor
    salary_result = predict_salary(ats_result['component_scores'])
    print(f"Predicted Salary: {salary_result['predicted_salary']} EGP")
    
    # Test Job Matcher
    job_result = match_jobs(ats_result['component_scores'])
    print(f"Top Job Match: {job_result['job_matches'][0]['industry'] if job_result['job_matches'] else 'None'}")
    
    print("Enhanced Models V2.0 ready for deployment!")
