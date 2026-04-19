import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import generate_synthetic_data, load_csv_data
from src.gradient_descent import fit_gradient_descent
from src.newton_optimizer import fit_newton
from src.loss_functions import predict_linear
from src.metrics import r2_score

st.set_page_config(page_title="ML Loss Optimization", layout="wide")

st.title("Machine Learning Loss Optimization")
st.markdown("Compare **Gradient Descent** vs **Newton's Method** for linear regression.")

# --- Sidebar Controls ---
st.sidebar.header("Data Configuration")
data_source = st.sidebar.radio("Data Source", ["Synthetic Data", "Upload CSV"])

X = None
y = None
use_synthetic = (data_source == "Synthetic Data")

if use_synthetic:
    st.sidebar.subheader("Synthetic Data Parameters")
    n_samples = st.sidebar.slider("Number of Samples", min_value=10, max_value=500, value=120)
    noise_std = st.sidebar.slider("Noise Level (Std Dev)", min_value=0.0, max_value=10.0, value=2.0)
    X, y = generate_synthetic_data(n_samples=n_samples, noise_std=noise_std)
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.sidebar.write("Columns:", df.columns.tolist())
        target_col = st.sidebar.selectbox("Select Target Column (y)", df.columns)
        feature_cols = st.sidebar.multiselect("Select Feature Columns (X)", [col for col in df.columns if col != target_col])
        if target_col and feature_cols:
            X = df[feature_cols].to_numpy(dtype=float)
            y = df[target_col].to_numpy(dtype=float)
    else:
        st.info("Please upload a CSV file to proceed.")

st.sidebar.header("Algorithm Hyperparameters")
st.sidebar.subheader("Gradient Descent")
gd_learning_rate = st.sidebar.number_input("Learning Rate", value=0.01, format="%f")
gd_max_iter = st.sidebar.slider("Max Iterations", 10, 1000, 300)

st.sidebar.subheader("Newton's Method")
newton_max_iter = st.sidebar.slider("Max Iterations (Newton)", 1, 50, 10)
newton_damping = st.sidebar.slider("Step Damping", 0.1, 1.0, 1.0)

# --- Main App ---
if X is not None and y is not None:
    # Train Models
    with st.spinner("Training models..."):
        gd_theta, gd_history = fit_gradient_descent(X, y, learning_rate=gd_learning_rate, max_iter=gd_max_iter)
        gd_preds = predict_linear(X, gd_theta)
        
        newton_theta, newton_history = fit_newton(X, y, max_iter=newton_max_iter, damping=newton_damping)
        newton_preds = predict_linear(X, newton_theta)

    # Metrics Layout
    st.subheader("Performance Metrics")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Gradient Descent")
        st.metric(label="Iterations to Converge", value=len(gd_history.losses))
        st.metric(label="Final MSE Loss", value=f"{gd_history.losses[-1]:.4f}", delta=f"{(gd_history.losses[-1] - gd_history.losses[0]):.4f}", delta_color="inverse")
        st.metric(label="R² Score", value=f"{r2_score(y, gd_preds):.4f}")

    with col2:
        st.markdown("#### Newton's Method")
        st.metric(label="Iterations to Converge", value=len(newton_history.losses))
        st.metric(label="Final MSE Loss", value=f"{newton_history.losses[-1]:.4f}", delta=f"{(newton_history.losses[-1] - newton_history.losses[0]):.4f}", delta_color="inverse")
        st.metric(label="R² Score", value=f"{r2_score(y, newton_preds):.4f}")

    # Plotting Layout
    st.markdown("---")
    st.subheader("Visualizations")
    plot_col1, plot_col2 = st.columns(2)
    
    with plot_col1:
        # Loss Convergence Plot
        fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
        ax_loss.plot(gd_history.losses, label="Gradient Descent", color='tab:blue')
        ax_loss.plot(newton_history.losses, label="Newton's Method", color='tab:orange')
        ax_loss.set_xlabel("Iteration")
        ax_loss.set_ylabel("MSE Loss")
        ax_loss.set_title("Loss Convergence Comparison")
        ax_loss.legend()
        ax_loss.grid(True)
        st.pyplot(fig_loss)

    with plot_col2:
        # Regression Fit Plot (only 2D if 1 feature)
        if X.shape[1] == 1:
            order = np.argsort(X[:, 0])
            x_sorted = X[order, 0]

            fig_fit, ax_fit = plt.subplots(figsize=(8, 5))
            ax_fit.scatter(X[:, 0], y, alpha=0.7, label="Actual Data", color='gray')
            ax_fit.plot(x_sorted, gd_preds[order], label="Gradient Descent Fit", color='tab:blue', linewidth=2)
            ax_fit.plot(x_sorted, newton_preds[order], label="Newton Fit", color='tab:orange', linewidth=2)
            ax_fit.set_xlabel("Feature (X)")
            ax_fit.set_ylabel("Target (y)")
            ax_fit.set_title("Regression Fit Comparison")
            ax_fit.legend()
            ax_fit.grid(True)
            st.pyplot(fig_fit)
        else:
            st.info("Regression Fit visualization is only available for 1D feature sets.")
