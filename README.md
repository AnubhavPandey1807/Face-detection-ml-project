# Face Detection ML Project

This project is a FastAPI application for face detection using `facenet_pytorch` and OpenCV.

## Getting Started

Follow these instructions to get the project up and running on your local machine.

### Prerequisites

You need Python 3.8+ installed on your system. Pip (Python's package manager) is required for installation.

### Installation Guide

1.  **Clone the repository** (if you are setting this up on a new machine):
    ```bash
    git clone github.com
    cd "Face detection ml project"
    ```

2.  **Create a Virtual Environment** to isolate the project dependencies:
    ```bash
    python -m venv venv
    ```
    *(Use `python3 -m venv venv` or `py -m venv venv` if `python` doesn't work)*

3.  **Activate the Virtual Environment**:

    *   **Windows (Command Prompt):**
        ```bash
        .\\venv\\Scripts\\activate
        ```
    *   **macOS / Linux (Bash):**
        ```bash
        source venv/bin/activate
        ```

4.  **Install Dependencies** from the `requirements.txt` file:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This step may take some time as it downloads PyTorch, OpenCV, and the model weights.*

### Running the Application

Once all dependencies are installed, start the FastAPI server using `uvicorn`:

```bash
uvicorn app.main:app --reload
