from dotenv import load_dotenv
import os


load_dotenv()
def main(message: str = "Hello from langgraph!") -> None:
    """Simple entry point to verify the environment is wired up."""
    print(message)


if __name__ == "__main__":
    main("Hello ReAct Langgraph with Function Calling!")
