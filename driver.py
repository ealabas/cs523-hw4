from pathlib import Path

import numpy as np

from HW4_Alabas import (
    softmax_loss_and_grad,
    numeric_gradient,
    train_sgd_momentum,
    tune_hyperparameters
)

def main():

    # load training and validation data
    data_dir = Path(__file__).resolve().parent / "data"

    X_train = np.loadtxt(data_dir / "X_train.csv", delimiter=",")
    y_train = np.loadtxt(data_dir / "y_train.csv", delimiter=",", dtype=int)

    X_val = np.loadtxt(data_dir / "X_val.csv", delimiter=",")
    y_val = np.loadtxt(data_dir / "y_val.csv", delimiter=",", dtype=int)

    # initial loss
    print("Task 1.1 - Softmax Loss")

    W = np.zeros((X_train.shape[1], np.max(y_train) + 1))
    loss, dW = softmax_loss_and_grad(W, X_train, y_train, reg=0)

    print("Initial loss:", loss)
    print("Expected loss:", np.log(3))
    print("Expected loss for 10 classes:", np.log(10))

    # gradient checking
    print("\nTask 1.2 - Gradient Checking")

    X_check = X_train[:25]
    y_check = y_train[:25]

    rng = np.random.default_rng(42)
    W_check = rng.standard_normal((3, 3))

    for reg in [0, 0.1]:

        loss, grad_analytic = softmax_loss_and_grad(
            W_check, X_check, y_check, reg
        )

        def loss_fn(W):
            return softmax_loss_and_grad(W, X_check, y_check, reg)[0]

        grad_numeric = numeric_gradient(loss_fn, W_check)

        numerator = np.abs(grad_analytic - grad_numeric)
        denominator = np.maximum(
            1e-8, np.abs(grad_analytic) + np.abs(grad_numeric)
        )

        max_relative_error = np.max(numerator / denominator)

        print(f"Regularization: {reg}")
        print(f"Loss: {loss:.8f}")
        print(f"Maximum relative error: {max_relative_error:.8e}")
        print("Gradient check:", "PASS" if max_relative_error < 1e-6 else "FAIL")

    # train with default parameters
    print("\nTask 2.1 - SGD with Momentum")

    W_trained, loss_history = train_sgd_momentum(X_train, y_train)

    train_predictions = np.argmax(X_train @ W_trained, axis=1)
    train_acc = np.mean(train_predictions == y_train)

    print("Number of steps:", len(loss_history))
    print(f"Initial minibatch loss: {loss_history[0]:.8f}")
    print(f"Final minibatch loss: {loss_history[-1]:.8f}")
    print(f"Training accuracy: {train_acc:.2%}")

    # hyperparameter tuning
    print("\nTask 2.2 - Hyperparameter Tuning")

    lrs = [1e-2, 1e-1, 5e-1]
    regs = [0, 1e-3, 1e-1]

    best_W, best_params, best_val_acc = tune_hyperparameters(
        X_train, y_train, X_val, y_val, lrs, regs
    )

    # load test data
    X_test = np.loadtxt(data_dir / "X_test.csv", delimiter=",")
    y_test = np.loadtxt(data_dir / "y_test.csv", delimiter=",", dtype=int)

    # evaluate selected model
    best_train_predictions = np.argmax(X_train @ best_W, axis=1)
    best_train_acc = np.mean(best_train_predictions == y_train)

    test_predictions = np.argmax(X_test @ best_W, axis=1)
    test_acc = np.mean(test_predictions == y_test)

    print("\nFinal Results")
    print("Best learning rate:", best_params["lr"])
    print("Best regularization:", best_params["reg"])
    print(f"Training accuracy: {best_train_acc:.2%}")
    print(f"Validation accuracy: {best_val_acc:.2%}")
    print(f"Test accuracy: {test_acc:.2%}")
    print("Correct predictions:", np.sum(test_predictions == y_test))
    print("Incorrect predictions:", np.sum(test_predictions != y_test))

if __name__ == "__main__":
    main()