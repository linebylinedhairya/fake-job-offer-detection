from src.warnings import find_warning_rules, find_language_rule_warnings

def test_payment_warning_rule():
    assert any(x["rule"] == "Upfront payment language" for x in find_warning_rules("Pay a registration fee to start"))

def test_personal_email_warning():
    assert any(x["rule"] == "Personal email contact" for x in find_warning_rules("contact hr@gmail.com"))

def test_hindi_rules_are_separate():
    assert find_language_rule_warnings("पंजीकरण शुल्क जमा करें", "Hindi / Hinglish")

def test_marathi_rules_are_separate():
    assert find_language_rule_warnings("नोंदणी शुल्क भरा", "Marathi / Hinglish")

def test_no_match_is_empty():
    assert find_language_rule_warnings("We invite you to interview next week", "Hindi / Hinglish") == []
