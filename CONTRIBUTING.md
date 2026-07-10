# Contributing to ApexOpt

Thank you for your interest in improving ApexOpt!

## How to Contribute

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-improvement`
3. Install dev dependencies: `pip install -e ".[dev]"`
4. Make your changes and add tests
5. Run the test suite: `pytest tests/ -v`
6. Submit a pull request

## Areas We Welcome

- New optimizer plugins (`@register_optimizer`)
- New benchmark functions (`@register_benchmark`)
- Documentation improvements
- Bug fixes and performance optimizations
- Visualization enhancements

## Code Style

- Follow existing patterns in the codebase
- Type hints on public functions
- Docstrings for classes and non-obvious methods
- Keep changes focused — one concern per PR

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
