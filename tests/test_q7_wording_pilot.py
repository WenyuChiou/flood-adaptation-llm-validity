from collections import Counter

from floodllm.personas import load_survey
from scripts.q7_wording_pilot import (
    CONDITIONS,
    MEASURES,
    REPEATS,
    make_prompt,
    make_tasks,
    select_rows,
)


def test_q7_pilot_is_balanced_and_paired(synthetic_survey):
    survey = synthetic_survey
    chosen = select_rows(survey)
    assert len(chosen) == len(set(chosen)) == 16
    cells = Counter((survey.loc[i, "_group"], survey.loc[i, "Q7"], survey.loc[i, "Q14"])
                    for i in chosen)
    assert len(cells) == 8
    assert set(cells.values()) == {2}
    tasks = make_tasks(chosen)
    assert len(tasks) == 16 * len(REPEATS) * len(MEASURES) * len(CONDITIONS)
    assert len(set(tasks)) == len(tasks)


def test_q7_pilot_changes_exactly_one_persona_sentence(synthetic_survey):
    survey = synthetic_survey
    for index in select_rows(survey):
        row = survey.loc[index]
        for measure in MEASURES:
            current, _, old, new = make_prompt(row, index, measure, "current")
            corrected, _, _, _ = make_prompt(row, index, measure, "survey_faithful")
            assert current.count(old) == 1
            assert corrected == current.replace(old, new, 1)


def test_pilot_direct_entrypoint_works_without_pythonpath(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "q7_wording_pilot.py"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path,
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
