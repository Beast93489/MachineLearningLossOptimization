from src.data_loader import generate_synthetic_data, load_csv_data
from src.gradient_descent import fit_gradient_descent
from src.loss_functions import predict_linear
from src.metrics import summarize_results
from src.newton_optimizer import fit_newton
from src.visualize import plot_loss_curves, plot_predictions


def main():
    # Toggle this flag to switch between synthetic and CSV data.
    use_csv = True

    if use_csv:
        X, y = load_csv_data(
            "data/sample_data.csv",
            feature_cols="study_hours",
            target_col="marks",
        )
    else:
        X, y = generate_synthetic_data()

    gd_theta, gd_history = fit_gradient_descent(X, y, learning_rate=0.01, max_iter=300)
    gd_preds = predict_linear(X, gd_theta)

    newton_theta, newton_history = fit_newton(X, y, max_iter=10, damping=1.0)
    newton_preds = predict_linear(X, newton_theta)

    summarize_results("Gradient Descent", gd_history, y, gd_preds)
    summarize_results("Newton's Method", newton_history, y, newton_preds)

    print("\nLearned parameters:")
    print(f"Gradient Descent theta: {gd_theta}")
    print(f"Newton theta: {newton_theta}")

    plot_loss_curves(gd_history, newton_history, output_dir="outputs")
    plot_predictions(X, y, gd_preds, newton_preds, output_dir="outputs")


if __name__ == "__main__":
    main()
