import sys
from importlib.metadata import distributions

def verify_setup():
    """Verify Python environment and package installation"""
    print(f"Python {sys.version}")
    print("\nInstalled packages:")
    for dist in distributions():
        print(f"{dist.metadata['Name']} == {dist.version}")

if __name__ == "__main__":
    verify_setup()