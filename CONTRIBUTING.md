# Contributing to Resume Booster V2.0

We welcome contributions to the Resume Booster V2.0 project! This document provides guidelines for contributing.

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- Git
- Basic knowledge of FastAPI and ML concepts

### Setup Development Environment

1. **Fork the repository**
   ```bash
   git clone https://github.com/moazmo/resume-booster-v2.git
   cd resume-booster-v2
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run tests**
   ```bash
   python ml_pipeline.py test
   ```

## 🎯 How to Contribute

### Reporting Bugs
- Use GitHub Issues
- Include Python version, OS, and error messages
- Provide steps to reproduce

### Suggesting Features
- Open GitHub Issue with "Feature Request" label
- Describe the feature and its use case
- Consider Egyptian market relevance

### Code Contributions

#### 1. Fork and Branch
```bash
git checkout -b feature/your-feature-name
```

#### 2. Make Changes
- Follow Python PEP 8 style guide
- Add docstrings to functions
- Update tests if needed

#### 3. Test Your Changes
```bash
# Run ML pipeline tests
python ml_pipeline.py test

# Start web app and test manually
cd webapp/backend
python professional_api.py
```

#### 4. Submit Pull Request
- Clear title and description
- Reference any related issues
- Include screenshots for UI changes

## 📝 Code Style

### Python
- Follow PEP 8
- Use type hints
- Maximum line length: 88 characters
- Use meaningful variable names

### Documentation
- Update README.md for new features
- Add docstrings for public functions
- Include usage examples

## 🧪 Testing

### Manual Testing
- Test web interface at http://localhost:8000/demo
- Upload different resume formats (PDF, DOCX)
- Test all API endpoints

### Automated Testing
```bash
python ml_pipeline.py run  # Full pipeline test
```

## 🏗️ Project Structure

```
Resume_Booster/
├── enhanced_ml_models_v2.py    # Core ML models
├── ml_pipeline.py              # CI/CD pipeline  
├── deploy_v2.py               # Deployment
├── webapp/backend/            # Web application
├── data/                      # Market data
└── models/                    # Model artifacts
```

## 🌍 Egyptian Market Focus

When contributing, consider:
- Local Egyptian companies and salaries
- Arabic language support
- Egyptian tech community (GDG Cairo, etc.)
- Local certification recognition

## 📋 Pull Request Checklist

- [ ] Code follows PEP 8 style
- [ ] Tests pass
- [ ] Documentation updated
- [ ] Egyptian market relevance considered
- [ ] Web interface tested manually
- [ ] No large files added (use Git LFS if needed)

## 🆘 Getting Help

- Open GitHub Issue for questions
- Check existing issues first
- Provide context and examples

## 📜 License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing to Resume Booster V2.0! 🚀
