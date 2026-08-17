# Contributing to Customer Segmentation

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/customer-segmentation.git
   cd customer-segmentation
   ```
3. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```
4. **Install development dependencies**:
   ```bash
   pip install -r requirements-dev.txt
   ```

## Development Workflow

### Code Style
- Follow **PEP 8** guidelines
- Use **Black** for code formatting:
  ```bash
  black src/ app.py train.py
  ```
- Check code quality with **Flake8**:
  ```bash
  flake8 src/
  ```

### Docstrings
- Write docstrings for all public functions
- Use Google-style docstrings with clear Args, Returns, and Examples sections
- Include type hints in function signatures

### Testing
- Write tests for new features
- Run tests before submitting PR:
  ```bash
  pytest tests/ -v --cov=src
  ```

### Making Changes

1. **Create a feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** with meaningful commits:
   ```bash
   git commit -m "Add feature: description of changes"
   ```

3. **Push to your fork**:
   ```bash
   git push origin feature/your-feature-name
   ```

4. **Create a Pull Request** on GitHub with:
   - Clear description of changes
   - Reference to related issues
   - Screenshots/results if applicable

## Issues & Bug Reports

When reporting bugs, please include:
- Python version and OS
- Steps to reproduce
- Expected vs actual behavior
- Error messages and tracebacks
- Dataset information (if applicable)

## Feature Requests

For feature requests, describe:
- What you want to add
- Why it would be useful
- Example use cases

## Code Review

- All PRs require at least one approval
- GitHub Actions CI must pass
- Code must follow project style guidelines
- Documentation must be updated

## Project Structure

```
customer-segmentation/
├── src/
│   ├── clustering.py      # K-Means training and evaluation
│   ├── data_loader.py     # Dataset loading and validation
│   ├── preprocessing.py   # Feature engineering and scaling
│   ├── profiling.py       # Segment analysis and profiling
│   ├── eda.py            # Exploratory data analysis
│   └── utils.py          # Helper utilities
├── app.py                # Streamlit dashboard
├── train.py              # Training pipeline
├── requirements.txt      # Production dependencies
├── requirements-dev.txt  # Development dependencies
└── README.md             # Documentation
```

## Key Areas for Contribution

1. **Model Improvements**
   - Compare with other clustering algorithms
   - Implement feature selection
   - Add hyperparameter tuning

2. **Dashboard Enhancements**
   - Add more visualizations
   - Implement export functionality
   - Add data filtering options

3. **Data Processing**
   - Add more data validation checks
   - Support additional file formats
   - Implement data imputation strategies

4. **Documentation**
   - Improve README
   - Add usage examples
   - Create tutorials

## Questions?

Feel free to open a GitHub Issue for questions or discussions.

Thank you for contributing! 🚀
