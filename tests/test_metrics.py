from src.personalizerecommender.metrics import catalog_coverage, intra_list_diversity


def test_coverage_and_diversity():
    recs = [["a", "b"], ["a", "c"]]
    cats = {"a": "x", "b": "y", "c": "x"}
    assert catalog_coverage(recs, 4) == 0.75
    assert 0 <= intra_list_diversity(recs, cats) <= 1
