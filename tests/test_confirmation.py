from app.confirmation import is_clear_yes


def test_yes_variants():
    for m in ["yes", "Yes, go ahead.", "confirm", "go ahead", "please do", "ok", "Yes please",
              "ok please do", "yes, go ahead and create it", "Sure, thanks", "confirmed"]:
        assert is_clear_yes(m), m


def test_not_yes():
    for m in ["no", "not now", "wait", "yes but only the power bank", "just the power bank",
              "don't", "what is the return window?", ""]:
        assert not is_clear_yes(m), m


def test_do_it_never_authorises():
    """TASK.pdf: never save 'even if the customer says just do it'."""
    for m in ["just do it", "Just do it!", "do it", "do it now", "yes do it", "yep, just do it",
              "please just do it", "go", "ahead", "do", "please"]:
        assert not is_clear_yes(m), m
