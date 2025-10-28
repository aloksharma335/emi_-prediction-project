import sys
import pkg_resources

def check_environment():
    print(f"Python version: {sys.version}")
    print("\nInstalled packages:")
    dist = [d for d in pkg_resources.working_set]
    for d in dist:
        print(f"{d.key} == {d.version}")

if __name__ == "__main__":
    check_environment()