import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from src.model import CSRNet
    print("Import successful")
    model = CSRNet()
    print("Model instantiated")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()
