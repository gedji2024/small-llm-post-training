from pathlib import Path

import pytest


@pytest.mark.parametrize("results", ["results/study2/RESULTS.md"])
def test_readme_tables_are_the_generated_ones(results):
    """Every results table of the README is copied from the generated file, without any change."""
    if not Path(results).exists():
        pytest.skip("the study has not been run yet")
    generated = Path(results).read_text()
    readme = Path("README.md").read_text().split("## Results")[1].split("\n## ")[0]
    tables = [b for b in readme.split("\n\n") if b.startswith("|")]
    assert tables
    for table in tables:
        assert table in generated
