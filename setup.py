from setuptools import setup, find_packages

setup(
    name='aipmt',
    version='0.1.0',
    description='Artificial intelligence precision medicine training',
    author='Yuchao Liang',
    packages=['aipmt'],
    install_requires=[
        'scikit-learn',
        'pandas',
        'tqdm',
        'matplotlib',
    ]
)
