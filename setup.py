from setuptools import find_packages, setup

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="mm-reason-bench",
    version="0.2.0",
    description="Multimodal reasoning benchmark for vision-language-audio models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Frank Du",
    url="https://github.com/frankdoer/mm-reason-bench",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=requirements,
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
