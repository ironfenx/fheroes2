"""An incorrect SKIP must count as regret just like an incorrect ATTACK."""
from inspect_contact_learning import contact_decision_regret


def main():
    assert contact_decision_regret(.8, "ATTACK") == .8
    assert contact_decision_regret(.8, "SKIP") == 0
    assert contact_decision_regret(-.6, "ATTACK") == 0
    assert contact_decision_regret(-.6, "SKIP") == .6
    assert contact_decision_regret(0, "ATTACK") == 0
    assert contact_decision_regret(0, "SKIP") == 0
    assert contact_decision_regret(.8, "MOVE") is None
    print("PASS: both wrong choices counted, ties zero, unsupported MOVE excluded")


if __name__ == "__main__":
    main()
