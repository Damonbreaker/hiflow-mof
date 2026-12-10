from setuptools import find_packages, setup


setup(
    name="uma-aligned-crystal-generation",
    version="0.1.0",
    packages=find_packages(
        include=[
            "aligned_pipeline",
            "aligned_pipeline.*",
            "cdvae",
            "cdvae.*",
            "diffcsp",
            "diffcsp.*",
        ]
    ),
)
