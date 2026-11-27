from llmport.scorers import score_case, values_match


def test_numbers_match_across_types_and_formatting():
    assert values_match(2500000, "2,500,000.00")
    assert values_match(5.25, "5.25%")
    assert values_match(3, 3.0)
    assert not values_match(2500000, 2.5)
    assert not values_match(5.25, "five")
    assert not values_match(1, True)


def test_strings_ignore_case_and_whitespace():
    assert values_match("Northwind  Logistics Ltd", " northwind logistics ltd")
    assert not values_match("GBP", "EUR")


def test_expected_null_means_not_stated():
    assert values_match(None, None)
    assert values_match(None, "   ")
    assert not values_match(None, "England and Wales")
    assert not values_match("x", None)


def test_score_case_counts_critical_and_hallucinated_fields():
    expected = {"a": 1, "b": "x", "c": None}
    score = score_case(
        expected, {"a": 1, "b": "y", "c": "made up"}, schema_valid=True, critical_fields=["a", "b"]
    )
    assert (score.correct_count, score.total) == (1, 3)
    assert (score.critical_correct, score.critical_total) == (1, 2)
    assert (score.hallucinated_count, score.null_expected_count) == (1, 1)
    assert not score.exact_match


def test_missing_output_field_is_wrong_but_not_hallucinated():
    score = score_case({"a": 1, "c": None}, {}, schema_valid=False, critical_fields=[])
    assert [f.correct for f in score.fields] == [False, True]
    assert score.hallucinated_count == 0


def test_non_object_output_scores_nothing_correct():
    score = score_case({"a": None, "b": 1}, None, schema_valid=False, critical_fields=["b"])
    assert score.correct_count == 0
    assert score.hallucinated_count == 0
    assert score.critical_total == 1
