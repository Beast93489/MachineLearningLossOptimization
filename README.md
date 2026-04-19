# Machine Learning Loss Optimization

This project demonstrates the differences in convergence between **Gradient Descent** and **Newton's Method** for linear regression. It includes a custom implementation of both optimization algorithms.

## Interactive Dashboard (New!)

We've added an interactive Streamlit dashboard to make it easy to experiment with hyperparameters and visualize the optimization journey dynamically.

### Setup

1. First, create a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate # On Windows: .venv\Scripts\activate
   ```

2. Install the necessary dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Project

To launch the interactive dashboard, run:
```bash
python -m streamlit run app.py
```

This will automatically open a browser window displaying the UI. You can seamlessly switch between dynamically generated synthetic data and your own custom `.csv` data, tweak learning rates, and visually compare how fast Newton's Method converges compared to standard Gradient Descent!

### Project Structure
- `app.py`: The Main Streamlit Dashboard
- `main.py`: The original CLI-based execution script
- `src/`: Core implementation containing the data loaders, optimization algorithms, and visualisation utilities
- `data/`: CSV data folder
