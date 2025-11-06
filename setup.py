#!/usr/bin/env python3
"""
Setup script for Simple Line Follower package.
"""

from setuptools import setup, find_packages
import os

# Read README file
def read_readme():
    with open('README.md', 'r', encoding='utf-8') as f:
        return f.read()

# Read requirements
def read_requirements():
    with open('requirements.txt', 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name='simple-line-follower',
    version='1.0.0',
    description='A computer vision system for detecting lines and calculating steering angles, optimized for Raspberry Pi 4',
    long_description=read_readme(),
    long_description_content_type='text/markdown',
    author='Simple Line Follower Project',
    author_email='',
    url='https://github.com/your-username/simple-line-follower',
    packages=find_packages(),
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Education',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Scientific/Engineering :: Image Recognition',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    python_requires='>=3.7',
    install_requires=read_requirements(),
    extras_require={
        'dev': [
            'pytest>=6.0',
            'pytest-cov>=2.0',
            'coverage>=5.0',
            'matplotlib>=3.3.0',
        ],
        'test': [
            'pytest>=6.0',
            'pytest-cov>=2.0',
            'coverage>=5.0',
        ],
        'viz': [
            'matplotlib>=3.3.0',
        ]
    },
    entry_points={
        'console_scripts': [
            'simple-line-follower=main:main',
        ],
    },
    include_package_data=True,
    package_data={
        'simple_line_follower': ['*.json'],
    },
    zip_safe=False,
    keywords='computer-vision line-detection raspberry-pi robotics opencv',
    project_urls={
        'Bug Reports': 'https://github.com/your-username/simple-line-follower/issues',
        'Source': 'https://github.com/your-username/simple-line-follower',
        'Documentation': 'https://github.com/your-username/simple-line-follower/blob/main/README.md',
    },
)