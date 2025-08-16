"""
CI/CD Pipeline for Resume Booster ML Models
Automated model training, testing, and deployment
"""

import os
import sys
import json
import shutil
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

# Add the project root to sys.path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from enhanced_ml_models_v2 import ModelManager, DataLoader, analyze_resume, predict_salary, match_jobs
except ImportError as e:
    print(f"Error importing enhanced models: {e}")
    sys.exit(1)

class MLPipeline:
    """ML Pipeline for automated model updates"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.models_dir = self.project_root / "models"
        self.backup_dir = self.project_root / "models_backup"
        self.test_data_dir = self.project_root / "test_data"
        
        # Create directories
        self.models_dir.mkdir(exist_ok=True)
        self.backup_dir.mkdir(exist_ok=True)
        self.test_data_dir.mkdir(exist_ok=True)
        
        self.manager = ModelManager()
        
    def run_full_pipeline(self) -> Dict[str, Any]:
        """Run complete CI/CD pipeline"""
        print("🚀 Starting Resume Booster ML Pipeline...")
        
        pipeline_results = {
            'timestamp': datetime.now().isoformat(),
            'status': 'success',
            'steps': {}
        }
        
        try:
            # Step 1: Data Validation
            print("📊 Step 1: Validating data sources...")
            data_validation = self.validate_data_sources()
            pipeline_results['steps']['data_validation'] = data_validation
            
            if not data_validation['success']:
                raise Exception("Data validation failed")
            
            # Step 2: Model Training
            print("🤖 Step 2: Training enhanced models...")
            training_results = self.train_models()
            pipeline_results['steps']['model_training'] = training_results
            
            # Step 3: Model Testing
            print("🧪 Step 3: Testing model performance...")
            test_results = self.test_models()
            pipeline_results['steps']['model_testing'] = test_results
            
            if not test_results['all_tests_passed']:
                raise Exception("Model testing failed")
            
            # Step 4: Backup Current Models
            print("💾 Step 4: Backing up current models...")
            backup_results = self.backup_current_models()
            pipeline_results['steps']['backup'] = backup_results
            
            # Step 5: Deploy New Models
            print("🚀 Step 5: Deploying new models...")
            deployment_results = self.deploy_models()
            pipeline_results['steps']['deployment'] = deployment_results
            
            # Step 6: Smoke Tests
            print("🔍 Step 6: Running smoke tests...")
            smoke_test_results = self.run_smoke_tests()
            pipeline_results['steps']['smoke_tests'] = smoke_test_results
            
            if not smoke_test_results['success']:
                print("❌ Smoke tests failed, rolling back...")
                self.rollback_models()
                raise Exception("Smoke tests failed, rolled back to previous version")
            
            print("✅ Pipeline completed successfully!")
            
        except Exception as e:
            print(f"❌ Pipeline failed: {e}")
            pipeline_results['status'] = 'failed'
            pipeline_results['error'] = str(e)
        
        # Save pipeline results
        self.save_pipeline_results(pipeline_results)
        return pipeline_results
    
    def validate_data_sources(self) -> Dict[str, Any]:
        """Validate that all required data sources are available"""
        data_loader = DataLoader()
        
        required_sources = [
            'communities',
            'certifications', 
            'remote_work',
            'specializations'
        ]
        
        validation_results = {
            'success': True,
            'sources_found': list(data_loader.market_data.keys()),
            'missing_sources': [],
            'data_quality': {}
        }
        
        # Check for missing sources
        for source in required_sources:
            if source not in data_loader.market_data:
                validation_results['missing_sources'].append(source)
                validation_results['success'] = False
            else:
                # Basic data quality check
                data = data_loader.market_data[source]
                validation_results['data_quality'][source] = {
                    'size_kb': len(str(data)) / 1024,
                    'has_content': bool(data),
                    'structure_valid': isinstance(data, dict)
                }
        
        return validation_results
    
    def train_models(self) -> Dict[str, Any]:
        """Train/update the enhanced models"""
        try:
            # Update data and retrain models
            version_path = self.manager.update_data_and_retrain()
            
            return {
                'success': True,
                'version_path': version_path,
                'timestamp': datetime.now().isoformat(),
                'model_versions': {
                    'ats_scorer': self.manager.ats_scorer.config.version,
                    'salary_predictor': self.manager.salary_predictor.config.version,
                    'job_matcher': self.manager.job_matcher.config.version
                }
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def test_models(self) -> Dict[str, Any]:
        """Test model performance with sample data"""
        test_results = {
            'all_tests_passed': True,
            'tests': {}
        }
        
        # Test data
        sample_cv = """
        Ahmed Mohamed
        Senior Software Engineer
        Email: ahmed.mohamed@email.com
        Phone: +20 12 3456 7890
        LinkedIn: linkedin.com/in/ahmedmohamed
        GitHub: github.com/ahmedmohamed
        
        Experience:
        Senior Software Engineer at Fawry (2021-Present)
        - Developed fintech solutions using Python, Django, and React
        - Improved payment processing efficiency by 35%
        - Led team of 5 developers in agile environment
        
        Software Engineer at ITWORX (2019-2021)
        - Built enterprise web applications using Java and Angular
        - Implemented microservices architecture with Docker and Kubernetes
        
        Education:
        Bachelor of Computer Science - Cairo University (2015-2019)
        
        Skills:
        Python, JavaScript, Java, React, Angular, Django, Spring Boot, AWS, Docker, Kubernetes, MySQL, PostgreSQL
        
        Certifications:
        AWS Certified Solutions Architect Associate
        Oracle Certified Professional
        
        Community:
        Active member of GDG Cairo
        Speaker at IBM Developer Egypt events
        
        Languages:
        Arabic (Native), English (Fluent)
        """
        
        try:
            # Test ATS Scorer
            print("  Testing ATS Scorer...")
            ats_result = analyze_resume(sample_cv)
            test_results['tests']['ats_scorer'] = {
                'success': True,
                'score': ats_result.get('overall_score', 0),
                'has_recommendations': bool(ats_result.get('recommendations')),
                'model_version': ats_result.get('model_version')
            }
            
            # Score should be reasonable (between 0 and 100)
            if not (0 <= ats_result.get('overall_score', 0) <= 100):
                test_results['tests']['ats_scorer']['success'] = False
                test_results['all_tests_passed'] = False
            
        except Exception as e:
            test_results['tests']['ats_scorer'] = {
                'success': False,
                'error': str(e)
            }
            test_results['all_tests_passed'] = False
        
        try:
            # Test Salary Predictor
            print("  Testing Salary Predictor...")
            # Create mock features from ATS result
            mock_features = {
                'years_experience': 6,
                'programming_languages': ['python', 'javascript', 'java'],
                'certifications': ['aws certified solutions architect'],
                'egyptian_company_experience': True,
                'community_involvement': True,
                'high_demand_skills_count': 5
            }
            
            salary_result = predict_salary(mock_features, "cairo")
            test_results['tests']['salary_predictor'] = {
                'success': True,
                'predicted_salary': salary_result.get('predicted_salary', 0),
                'currency': salary_result.get('currency'),
                'confidence': salary_result.get('confidence_score', 0)
            }
            
            # Salary should be reasonable for Egyptian market
            predicted = salary_result.get('predicted_salary', 0)
            if not (5000 <= predicted <= 100000):  # EGP range
                test_results['tests']['salary_predictor']['success'] = False
                test_results['all_tests_passed'] = False
            
        except Exception as e:
            test_results['tests']['salary_predictor'] = {
                'success': False,
                'error': str(e)
            }
            test_results['all_tests_passed'] = False
        
        try:
            # Test Job Matcher
            print("  Testing Job Matcher...")
            # Define mock features for job matcher test
            mock_features_for_jobs = {
                'years_experience': 6,
                'programming_languages': ['python', 'javascript', 'java'],
                'certifications': ['aws certified solutions architect'],
                'egyptian_company_experience': True,
                'community_involvement': True,
                'high_demand_skills_count': 5
            }
            
            job_result = match_jobs(mock_features_for_jobs)
            test_results['tests']['job_matcher'] = {
                'success': True,
                'matches_found': len(job_result.get('job_matches', [])),
                'has_career_progression': bool(job_result.get('career_progression')),
                'has_market_insights': bool(job_result.get('market_insights'))
            }
            
            # Should find at least one job match
            if len(job_result.get('job_matches', [])) == 0:
                test_results['tests']['job_matcher']['success'] = False
                test_results['all_tests_passed'] = False
            
        except Exception as e:
            test_results['tests']['job_matcher'] = {
                'success': False,
                'error': str(e)
            }
            test_results['all_tests_passed'] = False
        
        return test_results
    
    def backup_current_models(self) -> Dict[str, Any]:
        """Backup current production models"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = self.backup_dir / f"backup_{timestamp}"
            
            # Get current production models directory
            latest_version = self.manager.get_latest_version()
            if latest_version and Path(latest_version).exists():
                shutil.copytree(latest_version, backup_path)
                return {
                    'success': True,
                    'backup_path': str(backup_path),
                    'original_path': latest_version
                }
            else:
                return {
                    'success': True,
                    'message': 'No existing models to backup'
                }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def deploy_models(self) -> Dict[str, Any]:
        """Deploy newly trained models"""
        try:
            # Models are already saved by the training step
            # Just need to update the web app to use the latest version
            latest_version = self.manager.get_latest_version()
            
            return {
                'success': True,
                'deployed_version': latest_version,
                'timestamp': datetime.now().isoformat()
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def run_smoke_tests(self) -> Dict[str, Any]:
        """Run basic smoke tests on deployed models"""
        try:
            # Simple test with minimal CV
            simple_cv = "John Doe, Software Engineer, Python, JavaScript, 3 years experience"
            
            # Test basic functionality
            ats_result = analyze_resume(simple_cv)
            salary_result = predict_salary({'years_experience': 3, 'programming_languages': ['python']})
            job_result = match_jobs({'years_experience': 3, 'programming_languages': ['python']})
            
            return {
                'success': True,
                'ats_responsive': bool(ats_result),
                'salary_responsive': bool(salary_result),
                'job_matcher_responsive': bool(job_result)
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def rollback_models(self) -> Dict[str, Any]:
        """Rollback to previous model version"""
        try:
            # Find most recent backup
            backups = list(self.backup_dir.glob("backup_*"))
            if not backups:
                return {'success': False, 'error': 'No backups available'}
            
            latest_backup = max(backups, key=lambda p: p.stat().st_mtime)
            
            # Restore backup
            restore_path = self.models_dir / f"restored_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            shutil.copytree(latest_backup, restore_path)
            
            # Update manager to use restored models
            self.manager.load_models(str(restore_path))
            
            return {
                'success': True,
                'restored_from': str(latest_backup),
                'restored_to': str(restore_path)
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def save_pipeline_results(self, results: Dict[str, Any]):
        """Save pipeline execution results"""
        results_file = self.project_root / "pipeline_results.json"
        
        # Load existing results or create new
        all_results = []
        if results_file.exists():
            try:
                with open(results_file, 'r') as f:
                    all_results = json.load(f)
            except:
                all_results = []
        
        # Add current results
        all_results.append(results)
        
        # Keep only last 10 runs
        all_results = all_results[-10:]
        
        # Save results
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        results_file = self.project_root / "pipeline_results.json"
        
        if not results_file.exists():
            return {'status': 'never_run'}
        
        try:
            with open(results_file, 'r') as f:
                all_results = json.load(f)
            
            if not all_results:
                return {'status': 'never_run'}
            
            latest = all_results[-1]
            return {
                'status': latest['status'],
                'last_run': latest['timestamp'],
                'last_successful_run': self._get_last_successful_run(all_results)
            }
        except:
            return {'status': 'unknown'}
    
    def _get_last_successful_run(self, results: List[Dict[str, Any]]) -> str:
        """Get timestamp of last successful run"""
        for result in reversed(results):
            if result.get('status') == 'success':
                return result['timestamp']
        return 'never'

def main():
    """Main CLI interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Resume Booster ML Pipeline')
    parser.add_argument('command', choices=['run', 'status', 'test', 'rollback'], 
                       help='Command to execute')
    parser.add_argument('--verbose', '-v', action='store_true', 
                       help='Verbose output')
    
    args = parser.parse_args()
    
    pipeline = MLPipeline()
    
    if args.command == 'run':
        print("🚀 Running full ML pipeline...")
        results = pipeline.run_full_pipeline()
        
        if results['status'] == 'success':
            print("✅ Pipeline completed successfully!")
            return 0
        else:
            print(f"❌ Pipeline failed: {results.get('error', 'Unknown error')}")
            return 1
    
    elif args.command == 'status':
        status = pipeline.get_pipeline_status()
        print(f"Pipeline Status: {status['status']}")
        if 'last_run' in status:
            print(f"Last Run: {status['last_run']}")
        if 'last_successful_run' in status:
            print(f"Last Successful Run: {status['last_successful_run']}")
    
    elif args.command == 'test':
        print("🧪 Running model tests...")
        test_results = pipeline.test_models()
        
        if test_results['all_tests_passed']:
            print("✅ All tests passed!")
            return 0
        else:
            print("❌ Some tests failed!")
            for test_name, result in test_results['tests'].items():
                status = "✅" if result.get('success', False) else "❌"
                print(f"  {status} {test_name}")
            return 1
    
    elif args.command == 'rollback':
        print("🔄 Rolling back to previous version...")
        rollback_result = pipeline.rollback_models()
        
        if rollback_result['success']:
            print("✅ Rollback completed successfully!")
            return 0
        else:
            print(f"❌ Rollback failed: {rollback_result.get('error', 'Unknown error')}")
            return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
