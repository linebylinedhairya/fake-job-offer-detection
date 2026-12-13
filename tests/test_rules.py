from src.warnings import find_warning_rules, find_language_rule_warnings
from src.physical_safety import find_physical_safety_warnings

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

def test_physical_safety_rules_flag_controlled_documents():
    hits = find_physical_safety_warnings("The recruiter will hold your passport until the job contract ends.")
    assert any(x["category"] == "Movement or documents controlled" for x in hits)

def test_physical_safety_rules_do_not_flag_ordinary_offer():
    assert find_physical_safety_warnings("We invite you to a video interview next week.") == []

def test_physical_safety_rules_flag_forced_work_and_missing_safety_gear():
    hits = find_physical_safety_warnings("They will force you to work without safety equipment.")
    categories = {x["category"] for x in hits}
    assert "Threats or forced work" in categories
    assert "Unsafe work without protection" in categories

def test_physical_safety_rules_flag_colloquial_self_harm_threat_wording():
    hits = find_physical_safety_warnings("this jobwill make u kill urself")
    assert any(x["category"] == "Self-harm or coercive threat wording" for x in hits)

