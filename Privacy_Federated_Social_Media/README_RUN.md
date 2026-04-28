# How to Run the Project

## Prerequisites
Ensure (if not already) that you have the required Python packages installed:
```bash
pip install -r requirements.txt
```

## Running the Application
To run both the Backend API and the Frontend Interface, simply run the following command in your terminal:

```bash
python run_project.py
```

This script will:
1. Start the **FastAPI Backend** on port 8000.
2. Start the **Frontend Server** on port 8080.
3. Automatically open `http://localhost:8080` in your default web browser.

## Accessing Manually
- **Frontend**: [http://localhost:8080](http://localhost:8080)
- **Backend API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

## Stopping
Press `Ctrl+C` in the terminal to stop both services.
