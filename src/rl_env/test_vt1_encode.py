"""VT1 models are explicitly rejected after the VT2 migration."""
from test_vt2_encode import EncodeTests

if __name__ == "__main__":
    EncodeTests("test_model_compatibility").test_model_compatibility()
    print("PASS: VT1 observations/models cannot be resumed as VT2")
