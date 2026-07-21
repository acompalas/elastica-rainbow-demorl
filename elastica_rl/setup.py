#!/usr/bin/env python3
from setuptools import setup, find_packages

setup(
    name="elastica_rl",
    version="0.1.0",
    description="PyElastica environments for Rainbow-DemoRL",
    packages=find_packages(),
    install_requires=[
        "pyelastica",
        "numba",
        "scipy",
        "gymnasium",
        "matplotlib",
        "tqdm",
    ],
    python_requires=">=3.9",
)