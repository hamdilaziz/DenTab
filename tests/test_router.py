from dentab.router.core import exec_ops, heuristic_category, parse_number


def test_sum_and_diff():
    t = {"headers": ["x", "y"], "rows": [["1,50", "0,50"], ["2,50", "1,00"]], "roles": ["data", "data"]}
    ans, _ = exec_ops(t, [{"op": "SUM", "col": "x"}])
    assert ans == "4,00"
    ans, _ = exec_ops(t, [{"op": "DIFF", "a": {"op": "SUM", "col": "x"}, "b": {"op": "SUM", "col": "y"}}])
    assert parse_number(ans) == parse_number("2,50")


def test_lookup_and_kth():
    t = {"headers": ["id", "v"], "rows": [["a", "10"], ["b", "20"]], "roles": ["data", "data"]}
    ans, _ = exec_ops(t, [{"op": "LOOKUP", "key_col": "id", "key_value": "b", "target_col": "v"}])
    assert ans == "20"
    ans, _ = exec_ops(t, [{"op": "KTH_ROW", "k": 2, "target_col": "v"}])
    assert ans == "20"


def test_parse_number_formats():
    assert str(parse_number("1 234,56 €")) == "1234.56"
    assert str(parse_number("1.234,56")) == "1234.56"
    assert str(parse_number("1,234.56")) == "1234.56"
    assert parse_number("NR") is None


def test_heuristic_category_uses_whole_words():
    # "na" used to match inside "Nature", sending nearly every question to na_from_empty.
    q = "What is the sum of “Honoraires” for rows where “Nature de l'acte” = Couronne?"
    assert heuristic_category(q) == "aggregation_sum_conditional"
    assert heuristic_category("Which cell is empty (N/A) in “Panier”?") == "na_from_empty"
    assert heuristic_category("How many rows are “Couronne” in “Nature de l'acte”?") == "count_equals"
