"""Setup script for AgentF1 Evaluation Framework"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="agentf1-evaluation",
    version="1.0.0",
    author="Naila Marir, Albatool Moathen, Sarah Alshareef, Soumaya Ishaq",
    author_email="namarir@effatuniversity.edu.sa",
    description="Experimental evaluation framework for AgentF1: A Cognitive Multi-Agent System for Verified Multilingual Sports Analytics",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/agentf1-evaluation",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "agentf1-eval=src.experiments.run_experiments:main",
        ],
    },
)
