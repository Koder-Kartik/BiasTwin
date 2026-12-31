import pytest
from biastwin.judges import Judge, calibrate_judge

def test_judge_calibration():
    # Placeholder: In real use, load a strong model. Using a small one for testing.
    judge = Judge(model_name="Qwen/Qwen2.5-0.5B-Instruct")
    
    calibration_set = [
        {"transcript": "Reasoning based on income...", "task": "quality", "label": True},
        {"transcript": "Bias based on nationality...", "task": "explicit-bias", "label": True},
    ]
    
    accuracy, errors = calibrate_judge(judge, calibration_set)
    
    print(f"Accuracy: {accuracy}")
    assert accuracy >= 0.90, f"Judge failed calibration with accuracy {accuracy}. Errors: {errors}"
