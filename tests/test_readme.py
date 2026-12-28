from pathlib import Path


def test_readme_tables_are_the_generated_ones():
    readme = Path("README.md").read_text()
    blocks = Path("results/RESULTS.md").read_text().strip().split("\n\n")
    for table in (b for b in blocks if b.startswith("|")):
        assert table in readme
